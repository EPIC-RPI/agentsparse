"""The kernel's bytes against the attention unit's own builders (K1, the dk-attn boundary
review): the raw tail the kernel's appender and packer write must be byte-equal to the
unit's ``spa_frame.write_kv_image`` on the same codes (values two's complement in raw
pages), and the emulator's ``kappa_fixed`` must equal the unit's ``spa_core.kappa_fixed``
(half up), exact halves included.

Two layers: the frozen golden ``model/dk_unit_golden.json`` (the unit's builders run once
on seeded inputs; NumPy only, both interpreters), and a live cross-check against the
unit's code where the injector imports (skipped otherwise, with the reason). Before K1
the kernel wrote sign-magnitude values: the tail test fails on that form (the last test
shows it)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dk_exact as X
import dk_fp as F
import dk_kv as K
import dk_standin as S

GOLDEN = json.loads(Path(__file__).with_name("dk_unit_golden.json").read_text())
T, D = GOLDEN["T"], GOLDEN["D"]


def _codes(seed: int, n: int):
    rng = np.random.default_rng([seed, 0x7A11])
    k = rng.integers(-127, 128, (n, D))
    v = rng.integers(-127, 128, (n, D))
    sv = rng.integers(1, 65536, n)
    return np.concatenate([sv[:, None], k, v], axis=1)


@pytest.mark.parametrize("case", GOLDEN["tails"], ids=lambda c: f"seed{c['seed']}_n{c['n']}")
def test_kernel_tail_equals_the_units_image(case):
    tail = bytes(K.pack_tail(_codes(case["seed"], case["n"]), T, D, case["n"]))
    assert len(tail) == case["bytes"]
    assert hashlib.sha256(tail).hexdigest() == case["sha256"]


@pytest.mark.parametrize("case", GOLDEN["tails"][:2], ids=lambda c: f"seed{c['seed']}")
def test_stand_in_appender_writes_the_units_tail(case):
    words = _codes(case["seed"], case["n"])

    class Cfg:
        L, N_KV, T, HEAD_DIM, KVTAB_STRIDE = 1, 1, 16, 64, 640

    kv = S.ImageKV({"kv0_0": bytes(case["bytes"]), "kvtab": bytes(640)}, Cfg, 0, S.Defects())
    for w in words:
        kv.append(0, [list(map(int, w))])
    assert hashlib.sha256(bytes(kv.img[(0, 0)])).hexdigest() == case["sha256"]


def _f32(bits: str) -> np.float32:
    return np.uint32(int(bits, 16)).view(np.float32)


def test_kappa_fixed_equals_the_units_on_exact_halves_and_others():
    halves = 0
    for c in GOLDEN["kappa"]:
        x = _f32(c["bits"])
        want = (c["kappa_q"], c["kf"])
        assert F.kappa_fixed(x) == want, c
        assert S.StandIn.kappa_fixed(None, x) == want, c
        from fractions import Fraction
        assert X.kappa_fixed(Fraction(float(x))) == want, c
        halves += (int(c["bits"], 16) & 0xFF) == 0x80
    assert halves >= 20                       # the cases where half up and half even differ


def test_half_up_at_an_exact_half():
    # significand 0x800080: 0x8000 + 128/256 -> half up 0x8001 (half even would keep 0x8000)
    x = np.uint32((126 << 23) | 0x80).view(np.float32)
    assert F.kappa_fixed(x) == (0x8001, 16)


def test_the_old_sign_magnitude_tail_would_fail():
    case = GOLDEN["tails"][0]
    words = _codes(case["seed"], case["n"])
    img = bytearray(K.pack_tail(words, T, D, case["n"]))
    raw = 2 * T + 2 * T * D
    for t, w in enumerate(words):              # rewrite the values as before K1
        v0 = (t // T) * raw + 2 * T + T * D + D * (t % T)
        img[v0:v0 + D] = K.sm_byte(w[1 + D:]).tobytes()
    assert hashlib.sha256(bytes(img)).hexdigest() != case["sha256"]


def _unit():
    try:
        from agentsparse.bridge import injector

        injector.ensure(studies=True)
        from tmi_studies.units import spa_core, spa_frame
    except Exception as exc:                      # the CI venv has no injector
        pytest.skip(f"the attention unit's code is not importable here ({exc})")
    return spa_frame, spa_core


def test_live_against_the_units_builders():
    sf, core = _unit()
    prm = sf.FrameParams(t=T, d=D)
    for seed, n in ((11, 37), (12, 64)):
        w = _codes(seed, n)
        img = sf.write_kv_image(w[:, 1:1 + D], w[:, 1 + D:], w[:, 0], np.zeros((0, T)),
                                np.zeros((0, D)), boundary=0, sink=False, params=prm)
        tail = bytes(K.pack_tail(w, T, D, n))
        assert tail == bytes(img.data[img.tail_base:img.tail_base + len(tail)])
    rng = np.random.default_rng(13)
    for b in rng.integers(0x30000000, 0x3F800000, 200, dtype=np.uint32):
        for bits in (int(b), (int(b) >> 8 << 8) | 0x80):
            x = np.uint32(bits).view(np.float32)
            assert F.kappa_fixed(x) == core.kappa_fixed(float(x))


@pytest.mark.parametrize("case", GOLDEN["sink_tails"], ids=lambda c: f"seed{c['seed']}_b{c['boundary']}")
def test_tail_at_the_sink_on_base_equals_the_units(case):
    """a review: with the sink page on (C22) the unit's tail starts at ``base(POS) +
    2,080``, not 4 KiB aligned; the kernel's appender, run at that base (4 KiB splits
    included), writes the unit's bytes."""
    rng = np.random.default_rng([case["seed"], 0x7A11])
    n, b = case["n"], case["boundary"]
    k = rng.integers(-127, 128, (n, D))
    v = rng.integers(-127, 128, (n, D))
    sv = rng.integers(1, 65536, n)
    w = np.concatenate([sv[:, None], k, v], axis=1)[b:]
    tail = bytes(K.pack_tail(w, T, D, n - b, tail_base=case["tail_base"]))
    assert case["tail_base"] % 4096 == 2080 and len(tail) == case["bytes"]
    assert hashlib.sha256(tail).hexdigest() == case["sha256"]


def test_crossings_at_the_sink_on_base():
    """3.5's list: at ``tail_base mod 4096 = 2,080`` the first split writes are the value
    writes of tail tokens 1,023 and 1,054 (at 0 they were 1,039 and 1,070); never a key or
    ``sv`` write, at most one split per token."""
    assert [c[:2] for c in K.crossings(18464, 16, 64, 1100)] == [
        (1023, "values"), (1054, "values"), (1085, "values")]
    assert [c[0] for c in K.crossings(0, 16, 64, 1100)] == [1039, 1070]
    word = np.zeros(1 + 2 * D, dtype=np.int64)
    bursts = K.append_bursts(18464, 1023, word, T, D)
    assert len(bursts) == 4 and all(a // 4096 == (a + len(d) - 1) // 4096 for a, d, _ in bursts)
    with pytest.raises(ValueError):
        K.append_bursts(18464 + 16, 0, word, T, D)


def test_unit_attention_mode():
    """``DkEmulatorUnit.attend`` is the unit's ``attend_frame`` on the kernel's tail-only
    image (frames of a toy-D prefill), and differs from P5 on them (the kernel with the
    real unit is checked against this mode, `system_toyD_unit.toml`, never against P5)."""
    sf, _ = _unit()
    import dk_emu as E
    import dk_run as R

    m = R.manifest("system_toyD_unit.toml")
    emu = R.emulator(m)
    assert type(emu).__name__ == "DkEmulatorUnit"
    rng = np.random.default_rng(31)
    n = 21
    hist = {"k_new": rng.integers(-127, 128, (n, 2, D)), "v_new": rng.integers(-127, 128, (n, 2, D)),
            "sv_new": rng.integers(1, 65536, (n, 2))}
    qc = rng.integers(-127, 128, (2, 4, D))
    kappa = np.array([0.0011, 0.0023], dtype=np.float32)
    acc, den = emu.attend(qc, kappa, hist)
    p5 = E.DkEmulator.attend(emu, qc, kappa, hist)
    for j in range(2):
        img = sf.write_kv_image(hist["k_new"][:, j], hist["v_new"][:, j], hist["sv_new"][:, j],
                                np.zeros((0, T)), np.zeros((0, D)), boundary=0, sink=False,
                                params=sf.FrameParams(t=T, d=D))
        kq, kf = F.kappa_fixed(kappa[j])
        r = sf.attend_frame(img.descriptor(n - 1, ((4, 4, 0),), kq, kf, 4, dense=True), qc[j], img)
        assert np.array_equal(acc[j], r.acc) and np.array_equal(den[j], r.den)
        # same tail bytes as the kernel's own appender
        tail = bytes(K.pack_tail(np.concatenate([hist["sv_new"][:, j, None], hist["k_new"][:, j],
                                                 hist["v_new"][:, j]], 1), T, D, n))
        assert tail == bytes(img.data[img.tail_base:img.tail_base + len(tail)])
    assert not (np.array_equal(acc, p5[0]) and np.array_equal(den, p5[1]))


def test_kv_desc_templates_equal_the_units_descriptor():
    """a review follow-up (dk-qkv): the packer writes ``kv_desc[l, j]`` into kvtab
    bytes 0..63: the unit's ``KVImage.descriptor`` of the first decode row on the
    tail-only image, packed by ``pack_frame``, with every base the image's absolute base
    and the port tag (C10)."""
    import dataclasses

    import dk_config as C
    import dk_pack

    sf, _ = _unit()
    cfg = C.get("toy-D")
    n = 21
    rng = np.random.default_rng(41)
    hist = np.zeros((cfg.L, n, cfg.N_KV, 1 + 2 * D), dtype=np.int64)
    hist[..., 0] = rng.integers(1, 65536, (cfg.L, n, cfg.N_KV))
    hist[..., 1:] = rng.integers(-127, 128, (cfg.L, n, cfg.N_KV, 2 * D))
    cap = n + 8
    tab = dk_pack.pack_kv(hist, cfg, cap, bytes(cfg.L * cfg.N_KV * cfg.KVTAB_STRIDE))["kvtab"]
    stride = dk_pack.kv_img_stride(cfg, cap)
    assert stride % 4096 == 0 and stride % 16384 and stride >= -(-cap // T) * cfg.RAW_PAGE
    prm = sf.FrameParams(t=T, d=D)
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            w = hist[ly, :, j]
            pad = np.concatenate([w, np.r_[1, np.zeros(2 * D, np.int64)][None]])
            img = sf.write_kv_image(pad[:, 1:1 + D], pad[:, 1 + D:], pad[:, 0], np.zeros((0, T)),
                                    np.zeros((0, D)), boundary=0, sink=False, params=prm)
            d = img.descriptor(n, ((4, 4, 0),), 0, 0, cfg.G_Q, dense=True)
            base = ly * stride | j << 28
            d = dataclasses.replace(d, **{b: getattr(d, b) + base for b in (
                "cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")})
            want = sf.pack_frame(d, np.zeros((cfg.G_Q, D), np.int64))[:64]
            e0 = (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE
            assert tab[e0:e0 + 64] == want, (ly, j)


def test_unit_reference_refuses_outside_the_units_domain():
    """a review: DkEmulatorUnit checks the unit's refusal domain (kf >= -2 here);
    a frame outside it raises UnitRefusal (the unit would answer den = 0, status 6)."""
    _unit()
    import dk_emu as E
    import dk_run as R

    emu = R.emulator(R.manifest("system_toyD_unit.toml"))
    rng = np.random.default_rng(3)
    hist = {"k_new": rng.integers(-127, 128, (5, 2, D)), "v_new": rng.integers(-127, 128, (5, 2, D)),
            "sv_new": rng.integers(1, 65536, (5, 2))}
    qc = rng.integers(-127, 128, (2, 4, D))
    acc, den = emu.attend(qc, np.array([0.002, 0.001], dtype=np.float32), hist)
    assert np.all(den > 0)
    sf = _unit()[0]
    prm = sf.FrameParams(t=T, d=D)
    d = sf.FrameDesc(0, 0, 0, 0, 0, 0, 0, 0, 5, 40000, 20, 4, ((4, 4, 0),), dense=True,
                     sink=False)
    emu._domain(d, 4096, prm)                                    # inside: no refusal
    for bad, why in ((dict(kf=-3), "kf"), (dict(g=5), "g"), (dict(n_tail=400), "outside")):
        with pytest.raises(ValueError, match=why):  # the framework loads dk_emu under its own name
            emu._domain(dataclasses.replace(d, **bad), 4096, prm)


def test_kv_ports_hold_each_layer_at_its_base():
    import dk_config as C
    import dk_pack

    cfg = C.get("toy-D")
    rng = np.random.default_rng(5)
    n = 9
    hist = np.zeros((cfg.L, n, cfg.N_KV, 1 + 2 * D), dtype=np.int64)
    hist[..., 0] = rng.integers(1, 65536, (cfg.L, n, cfg.N_KV))
    hist[..., 1:] = rng.integers(-127, 128, (cfg.L, n, cfg.N_KV, 2 * D))
    ports, kv_bytes = dk_pack.kv_ports(hist, cfg, n + 4)
    stride = dk_pack.kv_img_stride(cfg, n + 4)
    assert kv_bytes == cfg.L * stride and all(len(b) == kv_bytes for b in ports.values())
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            tail = bytes(K.pack_tail(hist[ly, :, j], T, D, n + 4))
            assert ports[f"kv_{j}"][ly * stride:ly * stride + len(tail)] == tail


def test_edge_tensors_hold_the_edges():
    """``dk_emu.edge_tensors`` (the kernel's edge point, manifests ``system_toyB_edge.toml``
    and ``system_toyD_unit_edge.toml``): ``sigma`` not a power of two with ``inv_sigma``
    its ``recip``, embedding codes of -128, the head's rows in equal pairs; the toy's own
    tensors are left unchanged. An edge emulator's decode then ties at every step and C30's
    lower (even) id wins."""
    import dk_config as C
    import dk_emu as E
    import dk_run as R

    cfg = C.get("toy-B")
    t = E.make_tensors(cfg)
    e = E.edge_tensors(t, cfg)
    m, ex = np.frexp(e["sigma"].astype(np.float64))
    assert (m != 0.5).all()
    assert np.array_equal(e["inv_sigma"].view(np.uint32), F.recip(e["sigma"]).view(np.uint32))
    assert (e["emb"][:, [0, 7, cfg.D_MODEL - 1]] == -128).all() and (t["emb"] != -128).all()
    for n in ("w_head_hi", "w_head_lo", "m_head", "e_head"):
        assert np.array_equal(e[n][1::2], e[n][0::2]) and not np.array_equal(t[n][1::2], t[n][0::2])
    emu = R.emulator(R.manifest("system_toyB_edge.toml"))
    st = emu.prefill(R.prompt_tokens(1, cfg.VOCAB))
    assert int(st["token"]) % 2 == 0
