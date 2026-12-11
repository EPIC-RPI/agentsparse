"""d_hadq's golden (model/dk_hadq.py) against what it must be, independently of its code:
the integer transform against the Sylvester matrix, hand-checked conversions and codes, and
the fused codes against the float path's (kernel contract 6.1 had + act_quant)."""

import dk_elem as D
import dk_hadq as Q
import dkv_had as H
import numpy as np
from config import PARAMS

f32 = np.float32


def _sylvester(n):
    h = np.ones((1, 1), dtype=np.int64)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def test_full_growth_is_the_exact_integer_transform():
    rng = np.random.default_rng(5)
    for n in (64, 1024):
        q = rng.integers(-(2**23), 2**23, n)
        assert np.array_equal(Q.butterflies(q, 0), _sylvester(n) @ q)
    q = np.full(8192, -(2**23), dtype=np.int64)  # the widest value: -2^36 at W = 24
    assert Q.butterflies(q, 0)[0] == -(2**36)


def test_conversion_by_hand():
    b = lambda x: D.bits(np.array(x, dtype=f32))  # noqa: E731
    q, sat = Q.to_fixed(b([1.5, -1.5, 2.5, -0.75, 0.0, -0.0, 1e-30]), 0, 24)
    assert list(q) == [2, -2, 3, -1, 0, 0, 0] and not sat  # half away from zero
    q, sat = Q.to_fixed(b([1.0, -1.0]), 23, 24)            # 2^23: one above the top
    assert list(q) == [2**23 - 1, -(2**23)] and sat
    q, _ = Q.to_fixed(b([3.0]), 20, 24)
    assert list(q) == [3 << 20]


def test_example_codes_by_hand():
    """x = e_0 at n = 64, F = 10: y = 1024 everywhere; R = 1024, every code 255, z = 0, s =
    1024 2^-10 had_inv(64) / 255 = f32(1/8) * f32(1/255)."""
    x = np.zeros(64, f32)
    x[0] = 1
    c = D.cmd_word(1, arg0=3 | 10 << 8, arg1=64)
    run = Q.hadq_task([c, D.cmd_word(0xFF, phase=15)], {"mq": D.vec_words(x, 16)}, PARAMS)
    head = run.outputs["xq"][0]
    assert all((w >> (8 * i)) & 0xFF == 255 for w in run.outputs["xq"][1:] for i in range(32))
    assert (head >> 32) & 0xFF == 0
    assert head & 0xFFFFFFFF == D.fmul(int(D.bits(f32(0.125))), Q.RCP[255])[0]


def test_codes_close_to_the_float_path():
    rng = np.random.default_rng(9)
    x = (rng.standard_normal(8192) * 0.3).astype(f32)
    ref, _, _ = D.act_codes(H.had(x), 8)
    for mode in (0, 1):
        p = dict(PARAMS, HQ_MODE=mode, HQ_W=24)
        c = D.cmd_word(1, arg0=3 | 20 << 8, arg1=8192)
        run = Q.hadq_task([c, D.cmd_word(0xFF, phase=15)], {"mq": D.vec_words(x, 16)}, p)
        codes = np.array([(w >> (8 * i)) & 0xFF for w in run.outputs["xq"][1:]
                          for i in range(32)])
        assert np.max(np.abs(codes - ref)) <= 1 and np.mean(codes != ref) < 0.01


def test_planted_defect_changes_codes():
    rng = np.random.default_rng(3)
    y = Q.butterflies(rng.integers(-(2**20), 2**20, 1024), 0)
    a = Q.fused_codes(y, 255, PARAMS)[0]
    b = Q.fused_codes(y, 255, PARAMS, defect=True)[0]
    assert a != b


def test_block_scale_and_fraction_bits():
    """Block scale: the largest element lands in [2^(W-2), 2^(W-1)); Fq counts the floored
    stages the length reaches."""
    x = np.array([0.75, -3.0, 0.5, 1e-3] * 16, dtype=f32)  # e_max of 3.0: 128
    c = D.cmd_fields(D.cmd_word(1, arg1=64))
    p = dict(PARAMS, HQ_MODE=1, HQ_W=24)
    f = Q.scale_exp(D.bits(x).astype(np.uint64), 0, p)
    assert f == 24 + 125 - 128
    y, fq, sat = Q.transform(D.vec_words(x, 16), c, p, 0)
    assert fq == f and not sat and y[0] == Q.butterflies(Q.to_fixed(D.bits(x), f, 24)[0], 0)[0]
    assert Q.fq_of(5, 64, dict(PARAMS, HQ_SHIFT=0b1000101)) == 5 + 2


def test_i2f_scaled_by_hand():
    assert Q.i2f_scaled(3 << 20, 20) == (int(D.bits(f32(3.0))), False)
    assert Q.i2f_scaled(-(2**24 + 1), 0) == (int(D.bits(f32(-(2.0**24)))), False)  # to even
    assert Q.i2f_scaled(-1, 127) == (0x80000000, False)  # below 2^-126: -0
    assert Q.i2f_scaled(1, -128) == (0x7F800000, True)
    assert Q.i2f_scaled(0, 5) == (0, False)


def test_float_out_close_to_had():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(1024).astype(f32)
    c = D.cmd_word(1, arg0=20, arg1=1024)
    run = Q.hadqf_task([c, D.cmd_word(0xFF, phase=15)], {"mq": D.vec_words(x, 16)}, PARAMS)
    y, framed = D.vec_lanes(run.outputs["mh"], 16, 1024)
    ref = H.had(x)
    assert framed and np.max(np.abs(y - ref)) < 1e-5 * np.max(np.abs(ref))


def _quant_frames_restated(c, frame, p):
    """d_quant's frames for one command, restated from the kernel's rules (contract 6.1
    act_quant via the vendored emulator dkv_emu, 3.9 stubs), not from dk_elem.quant_job:
    returns (status, xq words, xs word)."""
    import dkv_emu as E
    import dkv_pack as PK

    site, n, w_e = c.arg0, c.arg1, p["W_E"]
    a4 = bool(c.flags & D.FLAG_A4)
    stub = (0, [int(a4) << 40 | (site & 0xFF) << 48 | 0x58510001 << 96 | 1 << 256], 1 << 63)
    if site > 4 or c.flags & D.FLAG_VOID:
        return (0 if c.flags & D.FLAG_VOID else 7,) + stub[1:]
    if n % 64 or not 64 <= n <= p["N_MAX"]:
        return (7,) + stub[1:]
    full = (1 << 32 * w_e) - 1
    if len(frame) != -(-n // w_e) or frame[-1] & full == full:
        return (8,) + stub[1:]
    x = D.floats(np.array([(w >> 32 * k) & 0xFFFFFFFF for w in frame for k in range(w_e)][:n],
                          dtype=np.uint32))
    try:
        with np.errstate(all="ignore"):
            v, z, sc, _ = E.act_quant(x, 4 if a4 else 8)
    except Exception:  # noqa: BLE001  (the emulator raises on a non-finite range)
        return (3,) + stub[1:]
    q = 15 if a4 else 255
    codes = np.clip(np.rint(np.asarray(v, dtype=np.float64)) + int(z), 0, q).astype(int)
    sb = int(D.bits(f32(sc)))
    xq = PK.xq_words(codes, int(z), site=site, a4=a4, s_x_bits=sb)
    return 0, [w | (int(k == len(xq) - 1) << 256) for k, w in enumerate(xq)], \
        sb | int(z) << 32 | site << 40


def test_other_sites_are_d_quants():
    """Every command of d_quant's cases but site 3, run as d_hadq (its golden: quant_job
    behind the dispatch), against d_quant's frames restated independently (a review
    F2): status, every xq word, the xs word, done tokens unmasked."""
    import dk_cases as C
    w_e, seen = PARAMS["W_E"], 0
    for name, case in C.CASES["d_hadq"](PARAMS, {}).items():
        if not name.startswith("q_"):
            continue
        pos = {"nq": 0, "aq": 0}
        xq = [w for w in case.run.outputs["xq"]]
        xs = list(case.run.outputs["xs"])
        for w, d in zip(case.cmds, case.run.done):
            c = D.cmd_fields(w)
            if c.opcode == D.OP_END:
                break
            if c.opcode != 1:
                assert d >> 72 & 0xFF == 7
                continue
            frame = []
            if c.arg0 <= 4:
                s = "aq" if c.arg0 == 1 else "nq"
                words = case.inputs[s]
                while True:
                    frame.append(words[pos[s]])
                    pos[s] += 1
                    if frame[-1] >> 32 * w_e & 1:
                        break
            st, want_xq, want_xs = _quant_frames_restated(c, frame, PARAMS)
            assert d == D.done_word(c, 4, st, 0), (name, hex(d))
            got_xq = xq[:len(want_xq)]
            del xq[:len(want_xq)]
            assert got_xq == want_xq, name
            assert xs.pop(0) == want_xs, name
            seen += 1
        assert not xq and not xs, name
    assert seen > 30


def _fused_rational(y, q, mq):
    """The fused quantiser's definition in exact rationals (a review)."""
    from fractions import Fraction as Fr
    from math import floor

    lo, hi = min(min(y), 0), max(max(y), 0)
    r = hi - lo
    if r == 0:
        return [0] * len(y), 0
    k = r.bit_length() + mq
    m = floor(Fr(q * 2**k, r) + Fr(1, 2))
    rnd = lambda v: floor(Fr(v * m, 2**k) + Fr(1, 2))  # noqa: E731
    z = min(max(rnd(-lo), 0), q)
    return [min(max(rnd(v) + z, 0), q) for v in y], z


def test_fused_codes_exact_rational():
    """fused_codes against the definition in exact rationals: R = 1, R a power of two,
    all-negative y (hi = 0, z near qmax), code ties (y M / 2^K = j + 1/2), random."""
    rng = np.random.default_rng(12)
    mq = PARAMS["HQ_MQ"]
    sets = [[0, 1, 0, 1], [0, -1, 0, 0], [-(2**20), 0, 2**19, 7], [-5, -3, -1, -4]]
    sets.append([0, 3, 1, 2])  # R = 3
    sets.append([0, 14, 7])  # R = 14: M rounds up, and y = 7 sits on that half
    sets += [list(rng.integers(-(2**36), 2**36, 64)), list(-rng.integers(0, 2**30, 64)),
             list(rng.integers(-3, 4, 64))]
    # ties: R = 2^L (M exact: 255 2^MQ), y odd multiples of 2^(L-1) / 255 do not exist in
    # integers, so take R = 510: M = floor(255 2^(9+MQ) / 510 + 1/2) = 2^(8+MQ); y M / 2^K
    # = y / 2: every odd y is a tie
    sets.append([0, 510] + list(range(1, 64, 2)))
    for q in (255, 15):
        for ys in sets:
            y = np.array(ys, dtype=np.int64)
            codes, z, _, _ = Q.fused_codes(y, q, PARAMS)
            want, wz = _fused_rational([int(v) for v in ys], q, mq)
            assert (codes, z) == (want, wz), ys[:6]


def test_fused_site_selection():
    """is_fused: QUANT with arg0 = 3 | F << 8 only; quant_job serves every other command."""
    f = lambda a0, op=1: Q.is_fused(D.cmd_fields(D.cmd_word(op, arg0=a0, arg1=64)))  # noqa: E731
    assert f(3) and f(3 | 0xFF << 8) and not f(0) and not f(3 | 1 << 16) and not f(3, 2)
    assert callable(D.quant_job)
