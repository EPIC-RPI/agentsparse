"""The golden model of the element tasks (model/dk_elem.py) against the kernel contract's
worked examples and the kernel emulator's own results on its own tensors."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import dk_cases as C  # noqa: E402
import dk_elem as D  # noqa: E402
import dkv_emu as E  # noqa: E402
import dkv_fp as F  # noqa: E402
import dkv_pack as P  # noqa: E402
import gen_tables  # noqa: E402
import kernel_caps  # noqa: E402
from config import PARAMS  # noqa: E402

f32 = np.float32
W = PARAMS["W_E"]


def hexs(x) -> list[str]:
    return [f"{int(v):08x}" for v in D.bits(np.atleast_1d(np.asarray(x, f32)))]


# .. the worked examples (kernel contract 1.3, 6.1, P4, P9) .................................


def test_contract_1_3a_activation_quantiser():
    codes, z, s = D.act_codes(np.array([-1.0, 0.5, 3.0, 0.0], f32), 4)
    assert list(codes) == [0, 6, 15, 4] and z == 4
    assert float(s) == 4.0 * float(f32(1 / 15))
    words = P.xq_words(codes, z, site=0, a4=True, s_x_bits=int(D.bits(s)))
    assert words[0] >> 96 == P.MAGIC_XQ and (words[0] >> 32) & 0xFF == 4


def test_contract_1_3b_row_scale():
    y = E.row_scale(np.array([3210000]), f32(0.25), np.array([20]))
    assert float(y[0]) == 0.765323638916015625


def test_contract_6_1_sum_sq_order():
    x = np.zeros(16, f32)
    x[0], x[4], x[12] = 1, 2.0**-12, 2.0**-12
    assert hexs(E.sum_sq(x)) == ["3f800000"]
    halves = F.ftz(np.square(x)[:8] + np.square(x)[8:])  # the order the contract warns of
    while len(halves) > 1:
        halves = F.ftz(halves[0::2] + halves[1::2])
    assert hexs(halves[0]) == ["3f800001"]


def test_contract_6_1_signed_flush():
    assert D.fmul(D.bits(f32(2.0**-70)), D.bits(f32(2.0**-70))) == (0x00000000, False)
    assert D.fmul(D.bits(f32(-2.0**-70)), D.bits(f32(2.0**-70))) == (0x80000000, False)


def test_contract_p4_constants():
    assert hexs([1 / 255, 1 / 15, 1 / 127, 1e-5]) == ["3b808081", "3d888889", "3c010204",
                                                      "3727c5ac"]
    assert PARAMS["RMS_EPS_BITS"] == 0x3727C5AC


def test_contract_p9a_rope():
    y = E.rope_apply(np.array([1.5, -0.75, 2.0, 0.25], f32),
                     np.array([0.8, 0.96, 0.6, 0.28], f32))
    assert hexs(y) == ["00000000", "bf4a3d70", "40200000", "3cf5c288"]


def test_contract_p9g_swiglu():
    y = E.swiglu(np.array([-20, -1.5, 0, 0.7, 3.25, 16], f32),
                 np.array([1, 2, -1, 0.5, -0.25, 3], f32))
    assert hexs(y) == ["80000000", "bf0c1a52", "80000000", "3e6f79b6", "bf483c6b", "42400000"]


def test_contract_p9h_argmax_and_runner_up():
    assert E.argmax_c30(np.array([-0.0, 0.0, -1.0], f32)) == 1
    assert D.runner_up(np.array([-0.0, 0.0, -1.0], f32)) == (1, 0)
    assert D.runner_up(np.array([2.5, 2.5, 1.0], f32)) == (0, 1)
    with pytest.raises(F.NonFinite):
        D.runner_up(np.array([1.0, np.nan], f32))


# .. the small pieces the hardware mirrors ...................................................


def test_bits_floats_and_words_round_trip():
    x = np.random.default_rng(1).standard_normal(40).astype(f32)
    assert np.array_equal(D.floats(D.bits(x)), x)
    words = D.vec_words(x, W)
    got, framed = D.vec_lanes(words, W, 40)
    assert framed and np.array_equal(got, x) and len(words) == D.nwords(40, W)
    assert all(int(v) == 0 for v in D.vec_lanes(words, W, len(words) * W)[0][40:])


def test_command_and_done_words():
    w = D.cmd_word(3, phase=4, layer=5, flags=6, step=7, arg0=8, arg1=9)
    c = D.cmd_fields(w)
    assert (c.opcode, c.phase, c.layer, c.flags, c.step, c.arg0, c.arg1) == (3, 4, 5, 6, 7, 8, 9)
    d = D.done_word(c, 16, 3, 42)
    assert d & (2**64 - 1) == 42 and d >> 64 & 0xFF == 16 and d >> 72 & 0xFF == 3
    assert d >> 80 & 0xFF == 4 and d >> 88 & 0xFF == 5 and d >> 96 == 0


def test_float_ops_and_flags():
    one, big = int(D.bits(f32(1))), int(D.bits(f32(3e38)))
    assert D.fadd(one, one) == (int(D.bits(f32(2))), False)
    assert D.fsub(one, one) == (0, False)
    assert D.fadd(big, big)[1] and D.fmul(big, big)[1]
    # a product just below 2^-126 that IEEE rounds up to it: the emulator keeps 2^-126
    assert D.fmul(0x3F7FFFFF, 0x00800000) == (0x00800000, False)
    rng = np.random.default_rng(2)
    for _ in range(50):
        v = int(D.bits(f32(rng.uniform(1, 2) * 2.0 ** int(rng.integers(-40, 40)))))
        g = C.class_b_partner(v, rng)
        if g is not None:
            assert D.fmul(v, g)[0] & 0x7FFFFFFF == 0x00800000


def test_ldexp_key_index_and_rsqrt_steps():
    assert D.ldexp_ftz(int(D.bits(f32(1.0))), -128)[1]  # contract 6.1: t infinite
    assert D.ldexp_ftz((1 << 23) | 0x7FFFFF, 1) == (0x00800000, False)
    assert D.ldexp_ftz((1 << 23) | 0x7FFFFE, 1) == (0, False)
    assert D.f32_key(0x80000000) < D.f32_key(0) < D.f32_key(0x3F800000)
    assert D.sig_index(0.0) == (512, 0.0) and D.sig_index(-16.0) == (0, 0.0)
    assert D.sig_index(float(np.nextafter(f32(16), f32(0)))) == (1023, 1.0)
    for n in (1 << 23, (1 << 25) - 1, 12345678):
        q = D.isqrt_floor(D.rsqrt_quotient(n))
        assert q == math.floor(2**40 / math.sqrt(n)) or q == math.isqrt((1 << 80) // n)


def test_sigmoid_table_header_is_current():
    assert gen_tables.OUT.read_text() == gen_tables.render()
    assert gen_tables.OUT_HAD.read_text() == gen_tables.render_had()


# .. the task goldens: refusals, framing, status 3 ...........................................


def _end():
    return D.cmd_word(D.OP_END, phase=D.PH_END)


def test_tasks_refuse_and_count():
    """A refused length reads the producers' frames to last and writes a stub on its
    output (frames whatever the status); an opcode the task does not have reads and writes
    nothing."""
    frame = C.frame(48, W)
    run = D.norm_task([D.cmd_word(1, arg1=48), D.cmd_word(2, arg1=64), _end()],
                      {"h": list(frame), "gain": list(frame)}, PARAMS)
    st = [d >> 72 & 0xFF for d in run.done]
    assert st == [D.ST_REFUSED, D.ST_REFUSED, 0] and run.done[-1] & 0xFF == 2
    assert run.done[-1] >> 80 & 0xFF == D.PH_END
    assert run.outputs["nq"] == [(1 << (32 * W + 1)) - 1]  # one stub word, last set
    with pytest.raises(ValueError, match="no last word"):
        D.norm_task([D.cmd_word(1, arg1=0), _end()], {"h": [], "gain": []}, PARAMS)


def _st(run):
    return [d >> 72 & 0xFF for d in run.done]


def test_refusals_do_not_starve_the_next_task():
    """The reviewer's R1 chains: every command moves its frames whatever its status, so a
    refusal's consumer reads a stub to its last and answers in turn."""
    lb = 32 * W
    # refused EMIT -> stub h -> refused NORM reads it (7), writes a stub nq -> QUANT reads
    # that as a short frame (8) and writes the stubs -> SCALE (7) on the stub xs and acc
    h = D.state_task([D.cmd_word(2, arg1=17), _end()], {"emb_h": [], "y_res": []},
                     PARAMS).outputs["h"]
    assert len(h) == 1 and h[0] >> lb & 1
    nr = D.norm_task([D.cmd_word(1, arg1=48), _end()], {"h": h, "gain": C.frame(48, W)},
                     PARAMS)
    q = D.quant_task([C.quant_cmd(0, 2048), _end()], {"nq": nr.outputs["nq"], "aq": [],
                                                       "mh": []}, PARAMS)
    assert _st(nr)[0] == D.ST_REFUSED and _st(q)[0] == D.ST_FRAME
    assert len(q.outputs["xq"]) == 1 and len(q.outputs["xs"]) == 1
    acc_stub = (1 << 129) - 1  # lin4's stub acc by the same rule
    rs = D.rscale_task([D.cmd_word(1, arg0=0, arg1=0), D.cmd_word(1, arg0=0, arg1=64), _end()],
                       {"xs": q.outputs["xs"] * 2, "acc": [acc_stub, acc_stub]}, PARAMS)
    assert _st(rs)[:2] == [D.ST_REFUSED, D.ST_FRAME] and len(rs.outputs["y_qkv"]) == 2
    # last early and late: status 8, the frames consumed to their own last
    x = D.vec_words(np.arange(128, dtype=f32) / f32(64), W)
    run = D.swiglu_task([D.cmd_word(1, arg1=64)] * 3 + [_end()],
                        {"y_gu": C.early(x, 3, lb) + C.late(x, C.frame(W, W), lb) + x}, PARAMS)
    assert _st(run) == [D.ST_FRAME, D.ST_FRAME, 0, 0]
    mq = run.outputs["mq"]  # early on word 2: the pair's word, a stub; then two whole frames
    assert mq[1] == D.stub("mq", W) and len(mq) == 2 + 2 * D.nwords(64, W)


def test_had_is_the_kernels():
    """d_had's golden is the kernel's dk_emu.had (vendored, run as cut out); the restated
    order 0 is the same bits, order 1 (DEFECT = 5) other bits on a spread vector; contract
    6.1's example: n = 8, e_0 gives every element 0x3eb504f3."""
    import dkv_had as H

    rng = np.random.default_rng(5)
    for n in (128, 1024, 8192):
        x = rng.standard_normal(n).astype(f32)
        assert H.had_order(x).tobytes() == H.had(x).tobytes()
    e0 = np.zeros(8, f32)
    e0[0] = 1
    assert set(D.bits(H.had(e0))) == {0x3EB504F3}
    assert int(D.bits(H.had_inv(8192))) == 0x3C3504F3 and H.had_inv(1024) == f32(2.0**-5)
    sp = (rng.standard_normal(1024) * np.exp2(rng.integers(-60, 60, 1024))).astype(f32)
    assert H.had_order(sp, 0).tobytes() != H.had_order(sp, 1).tobytes()
    e0 = np.zeros(32, f32)
    e0[0] = 1
    run = D.had_task([C.had_cmd(32), C.had_cmd(48), _end()],
                     {"mq": D.vec_words(e0, W) + C.frame(48, W)}, PARAMS)
    assert _st(run) == [0, D.ST_REFUSED, 0] and len(run.outputs["mh"]) == D.nwords(32, W) + 1


def test_tasks_flag_framing_and_nonfinite():
    x = np.ones(64, f32)
    words = D.vec_words(x, W)
    words[0] |= 1 << (32 * W)
    run = D.state_task([D.cmd_word(1, arg1=64), _end()],
                       {"emb_h": words[:1], "y_res": []}, PARAMS)
    assert run.done[0] >> 72 & 0xFF == D.ST_FRAME
    big = np.full(64, 3e38, f32)
    run = D.state_task([D.cmd_word(1, arg1=64), D.cmd_word(3, arg1=64), D.cmd_word(2, arg1=64),
                        _end()], {"emb_h": D.vec_words(big, W), "y_res": D.vec_words(big, W)},
                       PARAMS)
    # a non-finite sum leaves the state invalid: the EMIT answers 8 with a stub (K 3.9 rule 4)
    assert [d >> 72 & 0xFF for d in run.done] == [0, D.ST_NONFINITE, D.ST_FRAME, 0]
    assert run.outputs["h"] == [D.stub("h", W)]
    run = D.state_task([D.cmd_word(2, arg1=64), D.cmd_word(1, arg1=64, flags=D.FLAG_VOID),
                        D.cmd_word(2, arg1=64), D.cmd_word(1, arg1=64), D.cmd_word(2, arg1=64),
                        _end()], {"emb_h": D.vec_words(big, W) * 2, "y_res": []}, PARAMS)
    assert [d >> 72 & 0xFF for d in run.done] == [D.ST_FRAME, 0, D.ST_FRAME, 0, 0, 0]
    assert len(run.outputs["h"]) == 2 + D.nwords(64, W)  # invalid at reset; void LOAD


def test_quant_golden_rounds_after_the_zero_point():
    """rne(v) + z, not rne(v + z): with z odd an exact half tells them apart."""
    x = np.zeros(64, f32)
    x[0], x[1], x[2] = -127.0, 128.0, 0.5  # rg = 255: inv = 1, z = 127
    codes, z, _ = D.act_codes(x, 8)
    assert z == 127 and codes[2] == 127  # rne(0.5) = 0, + 127; rne(127.5) would be 128


# .. against the kernel emulator's own results ...............................................


needs_kernel = pytest.mark.skipif(kernel_caps.kernel_root() is None,
                                  reason="the kernel study is not beside this study")


@needs_kernel
@pytest.mark.parametrize("cfg", list(kernel_caps.MANIFESTS))
def test_task_goldens_reproduce_the_emulator(cfg):
    """Every element op of a prefill: the task golden gives the emulator's recorded result."""
    d = kernel_caps.load(cfg)
    emu = d["emu"]
    eps = D.floats(np.uint32(int(D.bits(f32(emu.cfg.RMS_EPS)))))
    p = dict(PARAMS, HEAD_DIM=emu.cfg.HEAD_DIM, G_Q=emu.cfg.G_Q,
             D_MAX=max(PARAMS["D_MAX"], emu.cfg.D_MODEL), N_MAX=max(PARAMS["N_MAX"], 2048))
    seen = set()
    last_y = None
    for name, args, res in d["calls"]:
        seen.add(name)
        if name == "rmsnorm":
            assert np.array_equal(D.rmsnorm(args[0], args[1], f32(eps)), res)
            run = D.norm_task([D.cmd_word(1, arg1=len(args[0])), _end()],
                              {"h": D.vec_words(args[0], W), "gain": D.vec_words(args[1], W)}, p)
            assert D.vec_lanes(run.outputs["nq"], W, len(res))[0].tobytes() == res.tobytes()
        elif name in C.QUANT_SITE:
            codes, z, s = D.act_codes(args[0], 8)
            assert np.array_equal(codes, res[0]) and z == res[1] and s == res[2]
        elif name in ("qkv_proj", "o_proj", "gu_proj", "down_proj", "lm_head"):
            acc, s_x, e = args
            assert E.row_scale(acc, s_x, e).tobytes() == np.asarray(res, f32).tobytes()
            if name == "qkv_proj":
                last_y = np.asarray(res, f32)
        elif name == "rope":
            got = E.rope_apply(args[0], args[1])
            assert got.tobytes() == np.asarray(res, f32).tobytes()
            run = D.rope_task([D.cmd_word(1, arg1=len(last_y)), _end()],
                              {"rope_tab": D.vec_words(args[1], W),
                               "y_qkv": D.vec_words(last_y, W)}, p)
            out = D.vec_lanes(run.outputs["qkv_r"], W, len(last_y))[0].reshape(
                emu.cfg.N_KV, emu.cfg.G_Q + 2, emu.cfg.HEAD_DIM)
            assert out[:, :-1].tobytes() == np.asarray(res, f32).tobytes()
        elif name == "swiglu":
            run = D.swiglu_task([D.cmd_word(1, arg1=len(args[0])), _end()],
                                {"y_gu": D.vec_words(C.interleave(args[0], args[1]), W)}, p)
            got = D.vec_lanes(run.outputs["mq"], W, len(res))[0]
            assert got.tobytes() == np.asarray(res, f32).tobytes()
        elif name == "had":
            run = D.had_task([C.had_cmd(len(args[0])), _end()],
                             {"mq": D.vec_words(args[0], W)}, dict(p, HAD_NMAX=8192))
            got = D.vec_lanes(run.outputs["mh"], W, len(res))[0]
            assert got.tobytes() == np.asarray(res, f32).tobytes()
        elif name == "add":
            assert D.add(args[0], args[1]).tobytes() == np.asarray(res, f32).tobytes()
        elif name == "argmax":
            run = D.argmax_task([D.cmd_word(1, arg1=len(args[0])), _end()],
                                {"y_logit": D.vec_words(args[0], W)}, p)
            assert run.done[0] & (2**64 - 1) == res
    assert seen == set(kernel_caps.OPS)


@pytest.mark.parametrize("task", sorted(C.CASES))
def test_every_case_builds(task):
    """Every case of a task: its golden run reads all input words (dk_elem raises if not)."""
    cases = C.CASES[task](PARAMS, {})
    assert cases and all(c.run.done for c in cases.values())


def test_quant_and_rscale_tasks_write_their_words():
    x = np.zeros(64, f32)
    x[:4] = [-1.0, 0.5, 3.0, 0.0]
    run = D.quant_task([C.quant_cmd(1, 64, a4=True, probe=True), _end()],
                       {"nq": [], "aq": D.vec_words(x, W), "mh": []}, PARAMS)
    assert len(run.outputs["xq"]) == 3 and run.outputs["pr_tap"] == run.outputs["xq"]
    assert run.outputs["xs"][0] >> 32 & 0xFF == 4 and run.outputs["xs"][0] >> 40 == 1
    assert run.outputs["xq"][1] & 0xFFFFFFFF == 0x04_0F_06_00  # codes 0, 6, 15, 4
    acc = [D.acc_word(3210000, 20, 0, 0, True)]
    run = D.rscale_task([D.cmd_word(1, arg0=2, arg1=1), _end()],
                        {"xs": [int(D.bits(f32(0.25)))], "acc": acc}, PARAMS)
    y = D.vec_lanes(run.outputs["y_gu"], W, W)[0]
    assert float(y[0]) == 0.765323638916015625 and not y[1:].any()


def test_conversion_and_rounding_own_functions():
    assert F.i2f(np.int64(2**24 + 1)) == f32(2**24) and F.i2f(np.int64(2**24 + 3)) == f32(2**24 + 4)
    assert list(F.rne(np.array([0.5, 1.5, 2.5, -0.5, -2.5]))) == [0, 2, 2, 0, -2]


# .. the kernel's frame model (vendored dk_graph at fea7bf6: contract 3.9, "the model wins")


def _graph():
    import importlib.util
    path = Path(__file__).resolve().parent / "vendor" / "dk_graph.py"
    spec = importlib.util.spec_from_file_location("dkv_graph", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dkv_graph"] = mod  # dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


STREAM_ID = {"emb_h": "S3", "h": "S4", "nq": "S5", "aq": "S6", "mq": "S7", "xq": "S8",
             "xs": "S9", "acc": "S11", "y_qkv": "S12", "y_res": "S13", "y_gu": "S14",
             "y_logit": "S15", "qkv_r": "S16", "pr_h": "S29", "pr_tap": "S30", "pr_tok": "S32",
             "gain": "S36", "rope_tab": "S37", "mh": "S38"}
ONE_WORD = {"xs", "pr_tok"}


def _frames(task, name, words):
    if name in ONE_WORD:
        return len(words)
    return sum(w >> (D.width(name, W) - 1) & 1 for w in words)


def _plan_cases():
    """(task, dk_graph op and args, flags, our command word, its input frames) for a clean,
    a void and a refused command of every opcode."""
    v = lambda n: D.vec_words(np.ones(n, f32), W)  # noqa: E731
    one = [D.acc_word(1, 0, 0, 0, True)]
    out = []
    for flags, n_ok in ((0, True), (D.FLAG_VOID, True), (0, False)):
        n = 64 if n_ok else 63
        out += [
            ("d_norm", "NORM", {}, D.cmd_word(1, flags=flags, arg1=n), {"h": v(n), "gain": v(n)}),
            ("d_quant", "QUANT", {"site": 0}, D.cmd_word(1, flags=flags | D.FLAG_PROBE, arg0=0, arg1=n),
             {"nq": v(n)}),
            ("d_quant", "QUANT", {"site": 3}, D.cmd_word(1, flags=flags, arg0=3, arg1=n), {"mh": v(n)}),
            ("d_swiglu", "SWIGLU", {}, D.cmd_word(1, flags=flags, arg1=n), {"y_gu": v(2 * n)}),
            ("d_rscale", "SCALE", {"dest": "gu"}, D.cmd_word(1, flags=flags, arg0=2,
                                                             arg1=1 if n_ok else 0),
             {"xs": [int(D.bits(f32(1.0)))], "acc": one}),
            ("d_argmax", "ARGMAX", {}, D.cmd_word(1, flags=flags, arg1=n if n_ok else 1),
             {"y_logit": v(n)}),
            ("d_had", "HAD", {}, D.cmd_word(1, flags=flags, arg1=n), {"mq": v(n)}),
            ("d_state", "LOAD", {}, D.cmd_word(1, flags=flags, arg1=n), {"emb_h": v(n)}),
            ("d_state", "ADD", {}, D.cmd_word(3, flags=flags, arg1=n), {"y_res": v(n)}),
            ("d_state", "EMIT", {}, D.cmd_word(2, flags=flags | D.FLAG_PROBE, arg1=n), {}),
        ]
        grp = (PARAMS["G_Q"] + 2) * PARAMS["HEAD_DIM"]
        out.append(("d_rope", "ROPE", {}, D.cmd_word(1, flags=flags, arg1=grp if n_ok else 5),
                    {"y_qkv": v(grp), "rope_tab": v(PARAMS["HEAD_DIM"])}))
    return out


def test_every_task_moves_the_frames_the_kernel_graph_plans():
    G = _graph()
    g = G.Graph(L=1, N_KV=2, P=2, E=1, HAD=True, n_steps=1)
    for task, op, arg, cmd, ins in _plan_cases():
        c = G.Cmd(unit=task, inst=0, op=op, phase="ATTN", step=0, layer=0, arg=arg,
                  probe=bool(cmd >> 24 & D.FLAG_PROBE), void=bool(cmd >> 24 & D.FLAG_VOID))
        want_in, want_out = {}, {}
        for st in G.plan(g, c):
            if st[0] in ("in", "out"):
                (want_in if st[0] == "in" else want_out)[st[1]] = st[2]
        ports = dict(D.PORTS[task])
        full = {s: list(ins.get(s, [])) for s, d in ports.items() if d == "in" and s != "cmd"}
        run = D.TASKS[task]([cmd, _end()], full, PARAMS)
        got_in = {STREAM_ID[s]: _frames(task, s, w) for s, w in full.items() if w}
        got_out = {STREAM_ID[s]: _frames(task, s, w) for s, w in run.outputs.items() if w}
        assert got_in == want_in, (task, op, hex(cmd >> 24 & 0xFF), got_in, want_in)
        assert got_out == want_out, (task, op, hex(cmd >> 24 & 0xFF), got_out, want_out)


# .. stubs by their mark (a review; kernel contract 3.9 point 9)


def _is_stub(name, frame):
    """A frame (or a one-word stream's word) that its consumer must read as a stub."""
    w = frame[-1]
    if name == "xs":
        return bool(w >> 63 & 1)
    if name == "pr_tok":
        return bool(w >> 255 & 1)
    if name in ("xq", "pr_tap"):
        return len(frame) == 1 and (w >> 64 & 0xFFFFFFFF) == 0
    return w == D.stub(name, W)


def _split(name, words):
    if name in ONE_WORD:
        return [[w] for w in words]
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w >> (D.width(name, W) - 1) & 1:
            out.append(cur)
            cur = []
    assert not cur, f"{name}: words after the last frame"
    return out


def _named_outputs(task, c):
    """The output streams a command names (dk_graph.plan's, by this study's port names),
    or None when it names no frame (an opcode the task does not have, a SCALE to no
    stream)."""
    if c.opcode not in D.OPC[task].values():
        return None
    probe = bool(c.flags & D.FLAG_PROBE)
    if task in ("d_quant", "d_hadq"):
        return ["xq", "xs"] + (["pr_tap"] if probe else [])
    if task == "d_rscale":
        return [D.DEST_STREAM[c.arg0]] if c.arg0 in D.DEST_STREAM else None
    if task == "d_state":
        return (["h"] + (["pr_h"] if probe else [])) if c.opcode == 2 else []
    return {"d_norm": ["nq"], "d_swiglu": ["mq"], "d_rope": ["qkv_r"], "d_argmax": ["pr_tok"],
            "d_had": ["mh"], "d_hadqf": ["mh"]}[task]


@pytest.mark.parametrize("task", sorted(D.TASKS))
def test_every_output_frame_of_a_nonzero_status_is_a_stub(task):
    """dk_graph.execute: every output frame of a command whose status is not 0, or that is
    void, is a stub, and no other frame is. Checked on every case of the task: each output
    stream cut into frames, frame k the k-th command's that names the stream."""
    seen = 0
    for name, case in C.CASES[task](PARAMS, {}).items():
        frames = {s: _split(s, w) for s, w in case.run.outputs.items()}
        at = {s: 0 for s in frames}
        for w, d in zip(case.cmds, case.run.done):
            c = D.cmd_fields(w)
            if c.opcode == D.OP_END:
                break
            outs = _named_outputs(task, c)
            quiet = bool(d >> 72 & 0xFF) or bool(c.flags & D.FLAG_VOID)
            for s in outs or []:
                fr = frames[s][at[s]]
                at[s] += 1
                assert _is_stub(s, fr) == quiet, (name, s, at[s] - 1, hex(d >> 72 & 0xFF))
                seen += quiet
        assert all(at[s] == len(frames[s]) for s in frames), (name, at)
    assert seen >= 4


def test_marked_and_stub_in():
    v = D.vec_words(np.ones(32, f32), W)
    assert not D.marked(v, "h", W) and D.marked(C.mark(v, W), "h", W)
    assert D.stub_in(C.mark(v, W), len(v), "h", W) and D.stub_in(v, len(v) + 1, "h", W)
    assert not D.stub_in(v, len(v), "h", W)
    row = D.acc_word(-1, -1, 0, 0, True)  # all ones in acc and e is data, not the mark
    assert not D.marked([row], "acc", W) and D.marked([row | 1 << 127], "acc", W)


def test_a_marked_frame_is_a_stub_input_at_any_length():
    """S1: every reader answers 8 to a frame whose last word carries the mark, at the
    count's length too, and a good frame after it is read as good."""
    v = lambda n: D.vec_words(np.ones(n, f32), W)  # noqa: E731
    m = lambda n: C.mark(v(n), W)  # noqa: E731
    grp = (PARAMS["G_Q"] + 2) * PARAMS["HEAD_DIM"]
    acc = [D.acc_word(r + 1, 0, 0, r, r == 31) for r in range(32)]
    accm = acc[:-1] + [acc[-1] | 1 << 127]
    runs = [
        D.norm_task([D.cmd_word(1, arg1=64)] * 3 + [_end()],
                    {"h": m(64) + v(64) + v(64), "gain": v(64) + m(64) + v(64)}, PARAMS),
        D.quant_task([C.quant_cmd(0, 64), C.quant_cmd(0, 64), C.quant_cmd(0, 64), _end()],
                     {"nq": m(64) + m(64) + v(64), "aq": [], "mh": []}, PARAMS),
        D.swiglu_task([D.cmd_word(1, arg1=64)] * 3 + [_end()],
                      {"y_gu": m(128) + m(128) + v(128)}, PARAMS),
        D.rope_task([D.cmd_word(1, arg1=grp)] * 3 + [_end()],
                    {"rope_tab": v(PARAMS["HEAD_DIM"]) + m(PARAMS["HEAD_DIM"])
                     + v(PARAMS["HEAD_DIM"]), "y_qkv": m(grp) + v(grp) + v(grp)}, PARAMS),
        D.rscale_task([D.cmd_word(1, arg0=1, arg1=32)] * 3 + [_end()],
                      {"xs": [int(D.bits(f32(1.0)))] * 3, "acc": accm + accm + acc}, PARAMS),
        D.argmax_task([D.cmd_word(1, arg1=64)] * 3 + [_end()],
                      {"y_logit": m(64) + m(64) + v(64)}, PARAMS),
        D.had_task([C.had_cmd(64)] * 3 + [_end()], {"mq": m(64) + m(64) + v(64)}, PARAMS),
    ]
    for run in runs:
        assert _st(run) == [D.ST_FRAME, D.ST_FRAME, 0, 0]
    run = D.state_task([D.cmd_word(1, arg1=64), D.cmd_word(2, arg1=64), D.cmd_word(1, arg1=64),
                        D.cmd_word(3, arg1=64), D.cmd_word(2, arg1=64), _end()],
                       {"emb_h": m(64) + v(64), "y_res": m(64)}, PARAMS)
    assert _st(run) == [D.ST_FRAME, D.ST_FRAME, 0, D.ST_FRAME, D.ST_FRAME, 0]


def test_the_reviews_chains_end_in_stubs():
    """exp/err_t.cpp of the review, in the golden: a late last (case 2) and an early last
    inside the final word (cases 1, 3, 4) leave a marked frame, whose consumer answers 8
    and writes stubs; a non-finite norm (case 5) is a stub at once."""
    grp = (PARAMS["G_Q"] + 2) * PARAMS["HEAD_DIM"]
    rows = 2 * grp
    for given in (rows + 32, rows - 7):
        acc = [D.acc_word(r + 1, 0, 0, r, r == given - 1) for r in range(given)]
        rs = D.rscale_task([D.cmd_word(1, arg0=0, arg1=rows), _end()],
                           {"xs": [int(D.bits(f32(1.0)))], "acc": acc}, PARAMS)
        y = rs.outputs["y_qkv"]
        assert _st(rs)[0] == D.ST_FRAME and len(y) == rows // W and y[-1] == D.stub("y_qkv", W)
        rp = D.rope_task([D.cmd_word(1, arg1=rows), _end()],
                         {"rope_tab": D.vec_words(np.ones(PARAMS["HEAD_DIM"], f32), W),
                          "y_qkv": y}, PARAMS)
        assert _st(rp)[0] == D.ST_FRAME and rp.outputs["qkv_r"][-1] == D.stub("qkv_r", W)
    nr = D.norm_task([D.cmd_word(1, arg1=512), _end()],
                     {"h": D.vec_words(np.full(512, 1e30, f32), W),
                      "gain": D.vec_words(np.ones(512, f32), W)}, PARAMS)
    assert _st(nr)[0] == D.ST_NONFINITE and nr.outputs["nq"] == [D.stub("nq", W)]
    q = D.quant_task([C.quant_cmd(0, 512), _end()], {"nq": nr.outputs["nq"], "aq": [],
                                                      "mh": []}, PARAMS)
    assert _st(q)[0] == D.ST_FRAME and q.outputs["xs"] == [1 << 63]
