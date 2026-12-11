"""The reference sequencer (`model/dk_seq.py`) on its own: the trace's shape, the scalar
checks, the count validation, the refusal rule with a planted status at every commanded
unit, the END counters' places in `stat`, and that adding an op is a table change."""

from __future__ import annotations

import pytest

import dk_seq as S
import seq_table as T

CFGS = ["toy-A", "toy-B", "toy-D", "l1b"]


def run(cfg, sc, plants=()):
    r = S.Responder(cfg, list(plants))
    return S.RefSeq(cfg, sc).run(r, r.end)


@pytest.mark.parametrize("name", CFGS)
@pytest.mark.parametrize("probe", [0, 1, 2])
def test_trace_shape(name, probe):
    cfg = S.config(name)
    sc = S.Scalars(3, 7, 5, probe=probe)
    assert S.check_scalars(cfg, sc) == 0 and S.validate(cfg, sc) == 0
    res = run(cfg, sc)
    assert res.status == 0 and res.steps_done == 3
    L = cfg.L
    n = res.cmds
    assert len(n["d_embed"]) == 3 + 1                        # EMBED a step, END
    assert len(n["d_argmax"]) == 3 + 1
    assert len(n["lin4"]) == 3 * (L * (3 + 1 + 3 + 1) + 2) + 1   # LOADX/RUN per phase
    assert len(n["w_rd"]) == 3 * (4 * L + 1) + 1
    assert len(n["kv_app"]) == 3 * L + 1
    n_probe = 2 + (L + 1 if probe >= 1 else 0) + (5 * L + 1 if probe == 2 else 0)
    assert len(n["d_probe"]) == 3 * n_probe + 1
    for port, words in n.items():                            # END last on every port
        assert S.cmd_fields(words[-1])["op"] == T.OP_END, port
        assert all(S.cmd_fields(w)["op"] != T.OP_END for w in words[:-1]), port
    # the token fed back (C16): EMBED's arg0 is the previous step's argmax
    emb = [S.cmd_fields(w)["a0"] for w in n["d_embed"][:-1]]
    assert emb == [5, S.token_of(cfg, 0), S.token_of(cfg, 1)]
    # progress written at each of the 4 L + 2 barriers of a step
    assert sum(1 for i, _ in res.stat if i == 3) == 3 * (4 * L + 2) + 1   # + the final image


def test_probe_flags():
    cfg = S.config("toy-B")
    for probe in (0, 1, 2):
        res = run(cfg, S.Scalars(2, 7, 5, probe=probe))
        emit = [S.cmd_fields(w) for w in res.cmds["d_state"] if S.cmd_fields(w)["op"] == 2]
        quant = [S.cmd_fields(w) for w in res.cmds["d_quant"][:-1]]
        # EMIT of ATTN and HEAD carry PROBE at level >= 1, MLP's never
        assert sum(f["flags"] & T.FLAG_PROBE for f in emit) == (2 * (cfg.L + 1)
                                                                 if probe >= 1 else 0)
        assert all(bool(f["flags"] & T.FLAG_PROBE) == (probe == 2) for f in quant)


def test_mode_flags_and_args():
    cfg = S.config("toy-B")
    mode = T.MODE_A4 | T.MODE_SPARSE | T.MODE_FORCED
    res = run(cfg, S.Scalars(2, 7, 5, mode=mode))
    for port, words in res.cmds.items():
        for w in words:
            f = S.cmd_fields(w)
            assert f["flags"] & 0xE == T.FLAG_A4 | T.FLAG_SPARSE | T.FLAG_FORCED, port
    pb = cfg.port_beats()
    st = [S.cmd_fields(w) for w in res.cmds["w_rd"][:-1]]
    # per step: qkv, o, gu, down of each layer, then the head; bases from contract 3.6
    want = []
    for ly in range(cfg.L):
        b = ly * pb["layer"]
        want += [(b, pb["qkv"]), (b + pb["qkv"], pb["o"]), (b + pb["qkv"] + pb["o"], pb["gu"]),
                 (b + pb["qkv"] + pb["o"] + pb["gu"], pb["down"])]
    want.append((cfg.L * pb["layer"], pb["head"]))
    assert [(f["a0"], f["a1"]) for f in st] == want * 2
    rope = [S.cmd_fields(w)["a0"] for w in res.cmds["r_rd"][:-1]]
    assert rope == [7] * cfg.L + [8] * cfg.L


BAD = [dict(n_steps=0), dict(n_steps=65536), dict(n_steps=513, probe=1),
       dict(pos0=2047, n_steps=2), dict(tok0=512), dict(mode=8), dict(probe=3),
       dict(attn_frames=7), dict(attn_dense=0), dict(mode=1, attn_dense=1)]


@pytest.mark.parametrize("bad", BAD)
def test_scalars_refused(bad):
    cfg = S.config("toy-B")
    kw = dict(n_steps=3, pos0=7, tok0=5)
    kw.update(bad)
    sc = S.Scalars(**kw)
    res = run(cfg, sc)
    assert res.status == S.status_word(T.ST_SCALARS, 0, 0, 0, 0)
    assert res.steps_done == 0
    # END only, but d_qkv and d_anorm: DRAIN (attn_frames stub frames per engine), then END
    assert all(len(w) == (2 if p in ("d_qkv", "d_anorm") else 1) for p, w in res.cmds.items())
    dr = S.cmd_fields(res.cmds["d_qkv"][0])
    assert (dr["op"], dr["phase"], dr["a1"]) == (T.OPC[("d_qkv", "DRAIN")], 15,
                                                 sc.filled(cfg).attn_frames)
    assert res.words[2] == 0


def test_forced_tok0_ignored():
    cfg = S.config("toy-B")
    sc = S.Scalars(3, 7, 9999, mode=T.MODE_FORCED)
    assert S.check_scalars(cfg, sc) == 0
    res = run(cfg, sc)
    assert res.status == 0
    assert [S.cmd_fields(w)["a0"] for w in res.cmds["d_embed"][:-1]] == [0, 0, 0]


def test_token_out_of_range():
    """An argmax value at or above VOCAB is never fed: dk_seq's own refusal, 0 fed."""
    cfg = S.config("toy-B")

    class Bad(S.Responder):
        def __call__(self, unit, w):
            out = super().__call__(unit, w)
            if unit == "d_argmax" and S.cmd_fields(w)["step"] == 0:
                f = S.done_fields(out[0])
                out[0] = S.done_word(f["unit"], 0, f["phase"], f["layer"], cfg.VOCAB)
            return out

    r = Bad(cfg)
    res = S.RefSeq(cfg, S.Scalars(3, 7, 5)).run(r, r.end)
    assert res.status == S.status_word(T.ST_REFUSED, 0, 0, T.PH["EMBED"], 1)
    assert [S.cmd_fields(w)["a0"] for w in res.cmds["d_embed"][:-1]] == [5, 0, 0]


def test_validate_catches_table_defect(monkeypatch):
    cfg = S.config("toy-B")
    real = T.ranges

    def tight(c):
        r = real(c)
        r[("d_state", "ADD")] = dict(r[("d_state", "ADD")], a1_max=32)
        return r

    monkeypatch.setattr(T, "ranges", tight)
    res = run(cfg, S.Scalars(3, 7, 5))
    assert res.status == S.status_word(T.ST_REFUSED, 0, 0, 0, 0)
    assert all(len(w) == (2 if p in ("d_qkv", "d_anorm") else 1) for p, w in res.cmds.items())


def plant_cases(cfg):
    """One planted status per commanded unit with a done token: its 5th command (or its
    last, when it has fewer), each code of 3.9 in turn."""
    base = run(cfg, S.Scalars(3, 7, 5, probe=2))
    codes = [2, 3, 5, 6, 7, 8, 9]
    out = []
    for i, u in enumerate(T.units(cfg)):
        if not (u.commanded and u.done):
            continue
        n = len(base.cmds[u.name]) - 1
        out.append((u.name, min(4, n - 1), codes[i % len(codes)]))
    return base, out


@pytest.mark.parametrize("name", ["toy-B", "toy-D"])
def test_planted_status_every_unit(name):
    cfg = S.config(name)
    sc = S.Scalars(3, 7, 5, probe=2)
    base, cases = plant_cases(cfg)
    uid = {u.name: u.uid for u in T.units(cfg)}
    for unit, k, code in cases:
        res = run(cfg, sc, [S.Plant(unit, k, code)])
        f = S.cmd_fields(base.cmds[unit][k])
        assert res.status == S.status_word(code, uid[unit], f["layer"], f["phase"],
                                           f["step"]), unit
        assert res.steps_done == f["step"]
        # the call runs to its end: the same words on every port, except EMBED's token
        # after the refusal's step (0)
        # VOID (policy 1) on the commands after the refusal's phase; END never
        void = ~(T.FLAG_VOID << 24)
        for port in base.cmds:
            got, want = res.cmds[port], base.cmds[port]
            assert len(got) == len(want), (unit, port)
            if port not in ("d_embed", "e_rd"):
                assert [g & void for g in got] == want, (unit, port)
        emb = [S.cmd_fields(w)["a0"] for w in res.cmds["d_embed"][:-1]]
        assert all(a == 0 for a in emb[f["step"] + 1:]), unit
        if f["step"] < 2:                         # a later step exists: its commands are void
            assert any(S.cmd_fields(w)["flags"] & T.FLAG_VOID for w in res.cmds["d_argmax"][:-1])


def test_first_refusal_is_the_root():
    """Two refusals in one phase: the first-issued command with a nonzero code is recorded,
    whatever its code and whatever order the tokens come in (the kernel's rule at edc092d:
    commands go out in dataflow order, so a consumer's 8 follows its producer's code)."""
    cfg = S.config("toy-B")
    sc = S.Scalars(2, 7, 5)
    res = run(cfg, sc, [S.Plant("d_quant", 0, 3), S.Plant("d_norm", 0, 8)])
    assert res.status == S.status_word(8, 3, 0, T.PH["ATTN"], 0)
    res = run(cfg, sc, [S.Plant("d_quant", 0, 8), S.Plant("d_norm", 0, 8)])
    assert res.status == S.status_word(8, 3, 0, T.PH["ATTN"], 0)
    res = run(cfg, sc, [S.Plant("d_quant", 0, 2), S.Plant("d_norm", 0, 3)])
    assert res.status == S.status_word(3, 3, 0, T.PH["ATTN"], 0)


def test_status4_out_of_order():
    cfg = S.config("toy-B")
    res = run(cfg, S.Scalars(2, 7, 5), [S.Plant("d_rope", 1, -1)])
    assert res.status == S.status_word(T.ST_ORDER, 8, 1, T.PH["ATTN"], 0)


def test_end_counters_and_status():
    cfg = S.config("toy-D")
    sc = S.Scalars(2, 7, 5, eos=77)
    res = run(cfg, sc)
    sw = T.stat_words(cfg)
    w = res.words
    assert w[0] == T.STAT_MAGIC and w[1] == 0 and w[2] == 2
    assert [w[11 + k] for k in range(cfg.P)] == [0] * cfg.P     # reserved (lin4: one END token)
    kvm, KV = 11 + cfg.P, cfg.N_KV                 # 3.9 at b53781a: N_KV words each
    for c in range(5):                               # kv_mem's five counters
        assert [w[kvm + c * KV + j] for j in range(KV)] == [2000 + 10 * c + j for j in range(KV)]
    assert [w[kvm + 5 * KV + j] for j in range(KV)] == [3000 + j for j in range(KV)]
    for c in range(3):                               # attn_rmux's three counters, E used
        assert [w[kvm + 6 * KV + c * KV + e] for e in range(cfg.E)] == [4000 + 10 * c + e
                                                                        for e in range(cfg.E)]
    assert w[sw["probe_bytes"]] == 5000 and w[sw["eos"]] == 77
    assert w[sw["n_steps"]] == 2 and w[sw["pos0"]] == 7
    # a status in an END token (attn_rmux's 9, 3.9) is the call's when nothing came before
    res = run(cfg, sc, [S.Plant("attn_rmux", -1, 9)])
    assert res.status == S.status_word(9, 13, 0, T.PH["END"], 2)


def test_adding_an_op_is_a_table_change():
    """The kernel revision A2 (``had``, da113ec): with the configuration's ``HAD`` set, one
    unit row and one command row; the MLP phase gets ``d_had HAD`` between ``d_swiglu`` and
    the ``down_in`` quantiser, everything else is unchanged."""
    a, b = S.config("toy-B", HAD=0), S.config("toy-B", HADQ=0)  # the float HAD graph (A2)
    ua, ub = [u.name for u in T.units(a)], [u.name for u in T.units(b)]
    assert [n for n in ub if n not in ua] == ["d_had"]
    pa = [(c.unit, c.op) for c in T.phases(a)["MLP"]]
    pb = [(c.unit, c.op) for c in T.phases(b)["MLP"]]
    i = pb.index(("d_had", "HAD"))
    assert pb[i - 1] == ("d_swiglu", "SWIGLU") and pb[i + 1] == ("d_quant", "QUANT")
    assert pb[:i] + pb[i + 1:] == pa
    assert S.validate(b, S.Scalars(2, 7, 5)) == 0


def test_hadq_is_a_table_change():
    """HADQ (kernel f2b71db, 2f22b0b): d_quant is d_hadq: no d_had unit or command, and the
    site-3 QUANT carries layer l's F (byte l % 4 of hq_f[l // 4]) in arg0[15:8], as
    `dk_pack.hq_quant_arg0`; the other QUANTs as before."""
    import dk_pack

    q, f = S.config("toy-B"), S.config("toy-B", HADQ=0)
    assert T.hadq(q) and not T.hadq(f)
    assert "d_had" not in [u.name for u in T.units(q)]
    assert [n for n in [u.name for u in T.units(f)] if n != "d_had"] == [u.name for u in T.units(q)]
    F = [-3, 17, 5, -128][: q.L]
    sc = S.Scalars(2, 7, 5, hq_f=tuple(dk_pack.hq_f_scalars(F)))
    assert S.validate(q, sc) == 0
    for ly in range(q.L):
        quants = [S.cmd_fields(w)["a0"] for u, op, w in S.phase_cmds(q, sc, "MLP", ly, 1, 5)
                  if u == "d_quant"]
        assert quants == [2, dk_pack.hq_quant_arg0(F[ly])]


def test_helpers_by_hand():
    """The small functions the HLS stages mirror, on hand-checked values."""
    cfg = S.config("toy-B")
    lb = cfg.port_beats()["layer"]
    assert S.arg_value(cfg, (T.K_CONST, 9), 3, 1, 100, 7) == 9
    assert S.arg_value(cfg, (T.K_LAYER, 0), 3, 1, 100, 7) == 1
    assert S.arg_value(cfg, (T.K_GAIN, 1), 3, 1, 100, 7) == 3
    assert S.arg_value(cfg, (T.K_WBASE, 5), 3, 1, 100, 7) == 5 + lb
    assert S.arg_value(cfg, (T.K_POS, 0), 3, 1, 100, 7) == 103
    assert S.arg_value(cfg, (T.K_TOKEN, 0), 3, 1, 100, 7) == 7
    assert S.arg_ok(cfg, "d_state", "ADD", 0, 64) and not S.arg_ok(cfg, "d_state", "ADD", 0, 72)
    assert S.arg_ok(cfg, "d_norm", "NORM", 4, 64) and not S.arg_ok(cfg, "d_norm", "NORM", 5, 64)
    assert not S.arg_ok(cfg, "d_norm", "NORM", 0, 48)          # not a power of two
    assert T.step_phases(cfg) == [("EMBED", 0), ("ATTN", 0), ("OPROJ", 0), ("MLP", 0),
                                  ("DOWN", 0), ("ATTN", 1), ("OPROJ", 1), ("MLP", 1),
                                  ("DOWN", 1), ("HEAD", 2)]
    w = S.end_word(S.Scalars(9, 0, 0, mode=T.MODE_A4))
    assert S.cmd_fields(w) == {"op": 0xFF, "phase": 15, "layer": 0, "flags": T.FLAG_A4,
                               "step": 9, "a0": 0, "a1": 0}
    tw = S.done_word(10, 5, 1, 0, 0, inst=1)
    assert S.token_code(tw, 10, 2, 1, 0, 1) == 5               # its own status
    assert S.token_code(tw, 10, 2, 1, 0, 0) == T.ST_ORDER      # inst 1, expected 0
    assert S.token_code(tw, 10, 2, 1, 1, 1) == T.ST_ORDER      # layer
    assert S.token_code(tw, 10, 2, 1, None, 1) == 5            # END: layer not checked
    assert S.token_code(None, 10, 2, 1, 0, 0) == T.ST_ORDER
    assert S.status_word(3, 9, 1, 3, 2) == 0x0000000203010903


def test_policy_void_marks_every_later_command():
    """Policy 1: the same words as policy 0, except that every command written after the
    refusal's phase carries FLAG_VOID; END never does."""
    cfg = S.config("toy-B")
    sc = S.Scalars(3, 7, 5, probe=1)
    pl = [S.Plant("d_rope", 1, 3)]                # step 0, layer 1's ATTN
    r0, r1 = S.Responder(cfg, pl), S.Responder(cfg, pl)
    a = S.RefSeq(cfg, sc, policy=0).run(r0, r0.end)
    b = S.RefSeq(cfg, sc, policy=1).run(r1, r1.end)                     # the default
    assert a.status == b.status and a.stat == b.stat
    n_void = 0
    for port in a.cmds:
        for wa, wb in zip(a.cmds[port], b.cmds[port]):
            fa, fb = S.cmd_fields(wa), S.cmd_fields(wb)
            later = (fa["step"], 0 if fa["phase"] == 0 else 1 + fa["layer"] * 4
                     + fa["phase"]) > (0, 1 + 1 * 4 + 1) and fa["op"] != T.OP_END
            assert fb["flags"] == fa["flags"] | (T.FLAG_VOID if later else 0), (port, fa)
            n_void += later
    assert n_void > 0
    clean = S.Responder(cfg)
    c0 = S.RefSeq(cfg, sc, policy=1).run(clean, clean.end)
    assert all(not S.cmd_fields(w)["flags"] & T.FLAG_VOID for ws in c0.cmds.values() for w in ws)


def test_policy_flags_by_hand():
    assert S.policy_flags(0, True) == 0 and S.policy_flags(1, False) == 0
    assert S.policy_flags(1, True) == T.FLAG_VOID == 0x10


def test_stat_client_requests():
    """The status block through sb_rw (kernel contract 3.10): a progress word is one write
    of beat 0, the final words one write of every beat, each request's status taken before
    the next, then the end of call; a refused final write of a clean call is written again
    with the refusal in word 1."""
    nw, base = 10, 4096
    c = S.StatClient(nw, base)
    final = [(i, 100 + i if i != 1 else 0, i == nw - 1) for i in range(nw)]
    words = [(3, 0x0101_0000_0005, False), (3, 0x0201_0000_0005, False)] + final
    req, block = c.run(words)
    hdr, i = [], 0
    while i < len(req) - 1:               # a write: its header, then `beats` data beats
        w = req[i]
        beats = w >> 32 & 0xFFFF
        hdr.append((w & 0xFFFFFFFF, beats, w >> 48 & 1, w >> 256))
        assert [b >> 256 for b in req[i + 1:i + 1 + beats]] == [0] * (beats - 1) + [1]
        i += 1 + beats
    assert hdr == [(base, 1, 1, 0), (base, 1, 1, 0), (base, 3, 1, 0)]
    assert req[-1] == S.sb_req_word(0, 0, False, True) and req[-1] >> 256 == 1
    assert req[1] == (1 << 256) | T.STAT_MAGIC | 0x0101_0000_0005 << 192
    assert block[:nw] == [v for _, v, _ in final] and block[nw:] == [0, 0]
    # the master refuses the final write (the third request): one more write records it
    req2, block2 = c.run(words, status=lambda n: 9 if n == 2 else 0)
    assert len(req2) == len(req) + 2
    assert block2[1] == S.status_word(9, 24, 0, T.PH["END"], 0) and block2[0] == 100
    assert block2[4:] == [0] * 8          # the refused beats were not written



def test_timing_words_follow_the_echoed_scalars():
    """Task clock-counter work: the clock words come after pos0 (every earlier index unchanged): the
    call's cycles, six per phase kind, one per done port; the timing words (no golden value:
    the comparisons skip exactly these) are the trip counts 4 to 10 and the clock words, and
    the reference sequencer writes 0 in every one of them."""
    for name in ("toy-B", "toy-D", "l1b"):
        cfg = S.config(name)
        sw = T.stat_words(cfg)
        n_done = sum(u.done for u in T.units(cfg))
        prb = 11 + cfg.P + 9 * cfg.N_KV
        assert (sw["probe_bytes"], sw["pos0"]) == (prb, prb + 5)
        assert (sw["clk_cycles"], sw["clk_phase"], sw["busy"]) == (prb + 6, prb + 7, prb + 13)
        assert sw["n_words"] == prb + 13 + n_done and 8 * sw["n_words"] <= 4096
        tw = T.timing_words(cfg)
        assert tw == list(range(4, 11)) + list(range(prb + 6, sw["n_words"]))
        r = S.Responder(cfg)
        res = S.RefSeq(cfg, S.Scalars(2, 7, 5)).run(r, r.end)
        assert len(res.words) == sw["n_words"] and all(res.words[i] == 0 for i in tw)
