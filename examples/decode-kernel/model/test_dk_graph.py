"""The refusal rule as an executable frame-count model (`model/dk_graph.py`; contract 3.9
as revised after a review).

- Clean calls end with every FIFO empty, every task ended, status 0.
- Under the rule (``void``): a refusal planted at every command of the call (every unit,
  phase, layer and step; codes 7 and 3, and 2 at ``lin4``, 5 at ``kv_app``), an engine's
  refused frame (``den = 0``) at every frame and an out-of-image K/V request at every
  frame each end the call: no hang, every FIFO drained, the engines served ``cfg_frames``,
  the status word the first refusal's, and no memory write a clean call does not make or
  that carries data computed from a refusal.
- The old rule (``stop``, 3.9 as written at K1 Part A) fails, and the model sees both of
  its failures: the hang (the engines short of ``cfg_frames``, ``xs`` stranded across the
  ATTN/OPROJ barrier) and ``kv_app``'s write at byte 0 of the K/V image.
- Two status words of `dk-seq`'s command-level model are reproduced.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import dk_config as C
import dk_graph as G

CONFIGS = [("toy-B", 1), ("toy-D", 2)]


def _g(name="toy-B", E=1, n_steps=2, probe=0, **kw):
    return G.Graph.of(C.get(name), E=E, n_steps=n_steps, probe=probe, **kw)


def _cmd(g, **want):
    return next(c.seq for c in G.commands(g)
                if all(getattr(c, k) == v for k, v in want.items()))


@pytest.mark.parametrize("name,E", CONFIGS)
@pytest.mark.parametrize("probe", [0, 1, 2])
@pytest.mark.parametrize("n_steps", [1, 3])
def test_clean_call(name, E, probe, n_steps):
    g = _g(name, E, n_steps, probe)
    r = G.run(g)
    assert r.ok and r.status is None and r.void_cmds == 0
    assert r.engine_frames == [g.frames_per_engine] * E
    kv = [w for w in r.writes if w[0] == "kv"]
    assert len(kv) == 3 * n_steps * g.L * g.N_KV            # three bursts an append
    assert not r.tainted_writes


@pytest.mark.parametrize("name,E", CONFIGS)
@pytest.mark.parametrize("probe", [0, 2])
def test_every_single_refusal_ends_the_call(name, E, probe):
    g = _g(name, E, 2, probe)
    clean = G.run(g)
    failures = []
    for c in G.commands(g):
        if c.unit == "w_rd":                     # answers no token: no status of its own
            continue
        codes = [7, 3] + ([2] if c.unit == "lin4" else []) + ([5, 8] if c.unit == "kv_app" else [])
        for code in codes:
            p = G.problems(g, (G.Fault("cmd", c.seq, code),), clean=clean)
            if p:
                failures.append((c.name, c.op, c.phase, c.step, c.layer, code, p))
    for e in range(E):
        for n in range(g.frames_per_engine):
            for f in (G.Fault("engine", n, inst=e), G.Fault("rmux", n * g.R, inst=e)):
                p = G.problems(g, (f,), clean=clean)
                if p:
                    failures.append((f, p))
    assert not failures, failures[:5]


def test_after_the_refusal_every_command_is_void():
    g = _g()
    seq = _cmd(g, unit="d_norm", phase="MLP", step=0, layer=0)
    r = G.run(g, (G.Fault("cmd", seq, 3),))
    sched = G.schedule(g)
    idx = next(i for i, x in enumerate(sched) if any(c.seq == seq for c in x[3]))
    later = sum(len(x[3]) for x in sched[idx + 1:])
    assert r.void_cmds == later and r.ok
    assert r.status == (3, G.UNIT_ID["d_norm"], G.PHASE["MLP"], 0, 0)
    # no K/V append after the refusal's phase: step 0 layer 1 and all of step 1 missing
    kv = {w[1:4] for w in r.writes if w[0] == "kv"}
    assert kv == {(j, 0, 0) for j in range(g.N_KV)}


def test_two_refusals_and_a_chain():
    """The reviewer's chains: a refusal at ``d_rope`` reaches ``d_qkv`` (8) and the
    appenders (8) as stubs, no append is written for that (step, layer); a second refusal
    later in the call changes nothing."""
    g = _g("toy-D", 2)
    a = _cmd(g, unit="d_rope", step=0, layer=1)
    b = _cmd(g, unit="d_norm", step=1, layer=0, phase="ATTN")
    clean = G.run(g)
    assert G.problems(g, (G.Fault("cmd", a, 3), G.Fault("cmd", b, 7)), clean=clean) == []
    r = G.run(g, (G.Fault("cmd", a, 3),))
    assert not any(w[0] == "kv" and w[2:4] == (0, 1) for w in r.writes)
    assert r.status == (3, G.UNIT_ID["d_rope"], G.PHASE["ATTN"], 1, 0)


def test_status_words_of_the_sequencer_study():
    """`dk-seq`'s command-level model on toy-B: a ``lin4`` refusal (2) at step 0,
    layer 1, OPROJ gives 0x2010502; an engine answer with ``den = 0`` at layer 1 gives
    ``d_anorm`` status 6, 0x1010e06."""
    g = _g()
    r = G.run(g, (G.Fault("cmd", _cmd(g, unit="lin4", phase="OPROJ", step=0, layer=1), 2),))
    assert r.ok and G.pack_status(r.status) == 0x2010502
    r = G.run(g, (G.Fault("engine", 2, inst=0),))      # frame (s 0, l 1, j 0)
    assert r.ok and G.pack_status(r.status) == 0x1010E06


@pytest.mark.parametrize("attn_frames", [None, 0, 3])
def test_scalar_refusal_drains_the_engines(attn_frames):
    g = _g(attn_frames=attn_frames)
    r = G.run(g, (G.Fault("scalars"),))
    assert r.ok and r.status == (1, 0, 0, 0, 0) and r.writes == []
    assert r.engine_frames == [g.frames_per_engine]


@pytest.mark.parametrize("pos0, kv_cap, refused", [(10, 12, False), (10, 11, True),
                                                    (0, 2, False), (5, None, False)])
def test_a_call_too_long_for_its_images_is_refused_at_start(pos0, kv_cap, refused):
    """Contract 2.1 ``kv_cap`` (2026-11-27, after `dk-qkv`'s reading of ``kv_app``):
    ``pos0 + n_steps > kv_cap`` is refused before any command (status 1, the engines
    drained, no K/V write); a call that fits runs clean."""
    g = _g(pos0=pos0, kv_cap=kv_cap)
    assert G.scalar_refusals(g) == ([f"pos0 + n_steps = {pos0 + g.n_steps} > kv_cap = "
                                     f"{kv_cap}"] if refused else [])
    r = G.run(g)
    if refused:
        assert r.ok and r.status == (1, 0, 0, 0, 0) and r.writes == []
        assert r.engine_frames == [g.frames_per_engine] * g.E
        assert G.problems(g) == []
    else:
        assert r.ok and r.status in (None, (0, 0, 0, 0, 0)) and r.writes


def test_the_dump_bounds_the_probed_steps():
    """Contract 2.1 ``n_steps`` (2026-11-27, the HBM-only map): at a probe level above 0 a
    call runs at most ``N_STEPS_PROBED`` steps and no more records than the dump's channel
    holds; at ``l1b`` the dump shares ``kv_7``'s channel, so ``kv_bytes`` comes off it. The
    bound is derived (``dk_pack.dump_geometry``, ``probed_steps_max``), not typed."""
    import dk_pack

    l1b = C.get("l1b")
    geo = dk_pack.dump_geometry(l1b)
    assert geo["rec_bytes"] == (32, 139_296, 405_568) and not geo["dump_shares_kv"]
    dump_base = dk_pack.small_regions(l1b, n_steps=0)["dump"]["base"]   # after rope and stat
    assert dump_base == 16_781_312 and geo["dump_room"] == dk_pack.PC_BYTES - dump_base
    # sbb alone on its channel (2026-11-28): kv_bytes does not bound it; 512 at every context
    assert dk_pack.probed_steps_max(geo, 2, 149_000_000) == 512
    assert dk_pack.probed_steps_max(geo, 0, 149_000_000) == dk_pack.N_STEPS_MAX
    g = G.Graph.of(l1b, E=2, n_steps=513, probe=2, kv_bytes=149_000_000)
    assert G.scalar_refusals(g) and G.expected_status(g, ()) == (1, 0, 0, 0, 0)
    assert not G.scalar_refusals(G.Graph.of(l1b, E=2, n_steps=512, probe=2, kv_bytes=1 << 30))
    # the derivation stays general: a dump beside a K/V port loses that port's bytes
    shared = {**geo, "dump_shares_kv": True}
    most = (geo["dump_room"] - 149_000_000) // 405_568
    assert dk_pack.probed_steps_max(shared, 2, 149_000_000) == most == 253
    toy = dk_pack.dump_geometry(C.get("toy-B"))
    assert not toy["dump_shares_kv"]                          # the toys: the dump's own channel
    assert G.scalar_refusals(_g(n_steps=513, probe=1)) and not G.scalar_refusals(_g(n_steps=512, probe=1))
    # a call refused for its dump: status 1 before any command, nothing written
    small = {"rec_bytes": (32, 1000, 2000), "dump_room": 4000, "dump_shares_kv": True}
    g = _g(n_steps=3, probe=1, dump=small, kv_bytes=1000)        # room 3,000: 3 records
    assert not G.scalar_refusals(g)
    g = _g(n_steps=3, probe=1, dump=small, kv_bytes=1001)
    r = G.run(g)
    assert r.ok and r.status == (1, 0, 0, 0, 0) and r.writes == [] and G.problems(g) == []


def test_the_small_buffer_masters_refuse_at_one_place():
    """Contract 2.1 / 3.9 as revised 2026-11-28 (33 HBM masters at most): ``sb_rd`` serves
    e_rd, g_rd, t_rd on `sba`, ``sb_rw`` serves r_rd, d_probe, dk_seq on `sbb`. A refused
    request (status 9) is answered whole; the client relays 9 in its done token and stubs
    its outputs; the call ends clean, its status the client's, no write a clean call does
    not make (a refused dump write writes nothing)."""
    g = _g(probe=1)
    clean = G.run(g)
    assert clean.ok and clean.status is None
    seen = set()
    for c in G.commands(g):
        for m, cl in G.SB_CLIENTS.items():
            if c.unit in cl and c.unit not in seen:
                seen.add(c.unit)
                f = G.Fault("sbmux", c.seq, inst=0 if m == "sb_rd" else 1)
                r = G.run(g, (f,))
                assert r.ok and r.status[:2] == (9, G.UNIT_ID[c.unit]), (c.unit, r.status)
                assert G.expected_status(g, (f,)) == r.status
                assert G.problems(g, (f,)) == [], (c.unit, G.problems(g, (f,)))
    assert seen == {"e_rd", "g_rd", "t_rd", "r_rd", "d_probe"}


def test_small_buffer_clients_as_built():
    """`dk-mem` 1855c18's clients (3.10): a client that will not work (its own 7, a
    stub input's 8, a void command) sends no request and writes its stub itself; a forced
    EMBED makes two requests (the beat holding the forced token, then the row); QCODES one
    write a frame (N_KV)."""
    g = _g(probe=2)
    sim = _sim(g)
    c = G.Cmd("g_rd", 0, "ROW", "ATTN", 0, 0, void=True)
    for _ in sim.execute("g_rd[0]", c):
        pass
    assert not sim.q.get("S41.1") and sim.q["S36"][-1].kind == G.STUB
    sim = _sim(g, (G.Fault("cmd", 7, 7),))
    c = G.Cmd("t_rd", 0, "ROW", "ATTN", 0, 0)
    c.seq = 7
    for _ in sim.execute("t_rd[0]", c):
        pass
    assert not sim.q.get("S41.2") and _status(sim, "t_rd[0]") == 7
    e = G.Cmd("e_rd", 0, "EMBED", "EMBED", 0, 0)
    assert [st[1] for st in G.plan(_g(forced=True), e)].count("S41.0") == 2
    assert [st[1] for st in G.plan(g, e)].count("S41.0") == 1
    q = G.Cmd("d_probe", 0, "QCODES", "ATTN", 0, 0)
    assert [st[-1] for st in G.plan(g, q) if st[1] == "S43.1"].count("wr") == g.N_KV
    r = G.run(_g(probe=2, forced=True))
    assert r.ok and r.status is None and G.problems(_g(probe=2, forced=True)) == []


def test_attn_rmux_needs_its_early_token():
    """Without the status-9 token at the refusal the call runs on with the zero responses'
    results: later appends carry refused data, and the status names END."""
    g = _g()
    p = G.problems(g, (G.Fault("rmux", 0),), early_token=False)
    assert any("refused data" in x for x in p) and any("status" in x for x in p)
    assert G.problems(g, (G.Fault("rmux", 0),)) == []


# .. the old rule: the model sees both failures (kept as the model's own check) ..............


def test_old_rule_hangs_with_xs_stranded():
    """3.9 as written at K1 Part A ("start no further phase, send END"): toy-B, two steps,
    a ``lin4`` header error in ATTN at step 0, layer 0 (the review's B1). The engines wait
    for their remaining frames, ``attn_rmux`` and ``kv_mem`` never end, and the ``o_in``
    quantiser's ``xs`` word (S9), which crosses the ATTN/OPROJ barrier, is stranded."""
    g = _g()
    p = G.problems(g, (G.Fault("cmd", _cmd(g, unit="lin4", op="RUN", phase="ATTN"), 2),),
                   rule="stop")
    assert "hang: dk_seq never returns" in p
    assert any(x.startswith("engines short of cfg_frames") for x in p)
    assert any(x.startswith("not drained") and "S9 1" in x for x in p)
    r = G.run(g, (G.Fault("scalars"),), rule="stop")
    assert not r.finished                                   # status 1: END at once hangs too


def test_old_rule_writes_byte_0_of_the_kv_image():
    """3.9 at K1 Part A zero-fills a refused unit's outputs: a refusal at ``d_qkv`` (3)
    sends six zero S17 words, and ``kv_app`` writes its three bursts at page_addr 0: byte
    0 of the image, layer 0's centroid region (the review's B2)."""
    g = _g()
    p = G.problems(g, (G.Fault("cmd", _cmd(g, unit="d_qkv"), 3),), rule="stop")
    assert any("('kv', 0, 'byte 0'" in x for x in p)


def test_importable_without_numpy_or_the_framework():
    here = Path(__file__).resolve().parent
    code = ("import sys; sys.path.insert(0, %r); import dk_graph, dk_config; "
            "bad = [m for m in ('numpy', 'agentsparse') if m in sys.modules]; "
            "assert not bad, bad" % str(here))
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_a_refused_append_is_recorded_as_the_appenders():
    """`dk-seq`'s finding (its ``test_model_finding_kv_app_8``): a planted 8 at
    ``kv_app`` was recorded as ``d_qkv``'s 8 (its stub acknowledgement). Now an
    acknowledgement with a status stubs ``d_qkv``'s later outputs without setting its
    status, so the appender's code is the call's, as ``expected_status`` says."""
    g = _g()
    f = G.Fault("cmd", _cmd(g, unit="kv_app", inst=0), 8)
    r = G.run(g, (f,))
    assert r.ok and r.status[1] == G.UNIT_ID["kv_app"] == G.expected_status(g, (f,))[1]


def test_state_is_invalid_after_reset():
    """`lin4`'s finding: a RUN with no LOADX before it hung the lane groups. A
    unit's state is invalid after reset: ``lin4 RUN`` before any ``LOADX``, ``d_state
    EMIT`` before any ``LOAD`` answer 8 with stubs, and the call still ends."""
    g = _g()
    sim = G._Sim(g, "void", (), True)
    gen = sim.execute("lin4[0]", G.Cmd("lin4", 0, "RUN", "ATTN", 0, 0))
    for k in range(g.P):
        sim.push(f"S10.{k}", G.Frame())
    for _ in gen:
        pass
    assert sim.q["S11"][0].kind == G.STUB and sim.q["done:lin4[0]"][0].ident[2] == 8
    sim = G._Sim(g, "void", (), True)
    for _ in sim.execute("d_state[0]", G.Cmd("d_state", 0, "EMIT", "ATTN", 0, 0)):
        pass
    assert sim.q["S4"][0].kind == G.STUB and sim.q["done:d_state[0]"][0].ident[2] == 8
    assert G.run(g).ok                       # a good call loads before it reads


def test_a_refused_request_is_answered_with_its_count_of_beats():
    """3.9 point 7: a refused request gets exactly ``beats`` zero-valued beats with
    ``last`` on the final one; the engine asserts the length (an empty answer hangs it)."""
    g = _g()
    sim = G._Sim(g, "void", (), True)
    sim.refused9 = [False]
    sim.push("rq.0", G.Frame(bad=True, beats=16))
    sim.push("rq.0", G.Frame(eoc=True))
    for _ in sim.rmux_rsp(0):
        pass
    beats = sim.q["S24.0"]
    assert len(beats) == 16 and [b.last for b in beats] == [False] * 15 + [True]
    assert all(b.kind == G.ZERO for b in beats)


def test_an_append_past_kv_bytes_is_refused_whole():
    """a review, dk-mem befa793: an append whose page passes ``kv_bytes`` is
    refused before any burst (status 5, acknowledged with it, ``d_qkv`` stubs that BUILD's
    frames); a token is written whole or not at all, at every append of the call."""
    g = _g()
    clean = G.run(g)
    n_app = g.n_steps * g.L
    for j in range(g.N_KV):
        for n in range(n_app):
            r = G.run(g, (G.Fault("kvwrite", n, inst=j),))
            assert r.ok and r.status[:2] == (5, G.UNIT_ID["kv_app"]), (j, n)
            assert G.expected_status(g, (G.Fault("kvwrite", n, inst=j),)) == r.status
            assert G.problems(g, (G.Fault("kvwrite", n, inst=j),)) == [], (j, n)
            assert not r.tainted_writes and set(r.writes) <= set(clean.writes)
            toks = {}
            for w in r.writes:
                if w[0] == "kv":
                    toks.setdefault(w[1:4], set()).add(w[4])
            assert all(b == {0, 1, 2} for b in toks.values())       # whole or nothing


def test_kv_mem_alone_refusing_a_read_is_unsafe():
    """a review: a read only ``kv_mem`` refuses has no early token: the zero beats'
    results are appended in later layers, and the status names END. So ``attn_rmux`` applies
    every check ``kv_mem`` makes (alignment, 1 to 16 beats, no 4 KiB crossing, the bound):
    the refusal is then the router's, with its early token (``Fault("rmux")``)."""
    g = _g()
    p = G.problems(g, (G.Fault("kvmem", 0, inst=0),))
    assert any("refused data" in x for x in p)
    assert G.problems(g, (G.Fault("rmux", 0),)) == []


def test_a_token_nothing_owes_is_status_4():
    """a review: a second done token for one command is status 4 at that phase, and
    the call ends."""
    g = _g()
    seq = _cmd(g, unit="d_norm", phase="MLP", step=0, layer=1)
    r = G.run(g, (G.Fault("spurious", seq),))
    assert r.ok and r.status == (4, G.UNIT_ID["d_norm"], G.PHASE["MLP"], 1, 0)


# .. one test per rule of 3.9 (a review: each fails when its rule is changed) ......


def _exec(sim, name, cmd, inputs=None):
    for s, frames in (inputs or {}).items():
        for f in frames:
            sim.push(s, f)
    for _ in sim.execute(name, cmd):
        pass
    return sim.q[f"done:{name}"].pop()[0:1] and sim.q  # noqa


def _sim(g=None, faults=()):
    return G._Sim(g or _g(), "void", tuple(faults), True)


def _status(sim, name):
    return sim.q[f"done:{name}"][-1].ident[2]


def _lin4(sim, op, void=False, seq=0):
    c = G.Cmd("lin4", 0, op, "ATTN", 0, 0, void=void)
    c.seq = seq
    return c


def test_rule4_a_void_load_leaves_the_state_invalid():
    g = _g()
    sim = _sim(g)
    sim.push("S8", G.Frame())
    for _ in sim.execute("lin4[0]", _lin4(sim, "LOADX", void=True)):
        pass
    for k in range(g.P):
        sim.push(f"S10.{k}", G.Frame())
    for _ in sim.execute("lin4[0]", _lin4(sim, "RUN", seq=1)):
        pass
    assert _status(sim, "lin4[0]") == 8 and sim.q["S11"][-1].kind == G.STUB


def test_rule4_a_run_consumes_the_vector():
    """`lin4` U1 (0d0560d): one RUN a LOADX. LOADX, RUN answers 0; a second RUN on
    the same LOADX answers 8 with a stub, a void RUN consumes it too, and a new LOADX
    makes the next RUN good again."""
    g = _g()
    sim = _sim(g)

    def run(seq, void=False):
        for k in range(g.P):
            sim.push(f"S10.{k}", G.Frame())
        for _ in sim.execute("lin4[0]", _lin4(sim, "RUN", void=void, seq=seq)):
            pass
        return _status(sim, "lin4[0]"), sim.q["S11"][-1].kind

    def loadx(seq):
        sim.push("S8", G.Frame())
        for _ in sim.execute("lin4[0]", _lin4(sim, "LOADX", seq=seq)):
            pass

    loadx(1)
    assert run(2) == (0, G.DATA)
    assert run(3) == (8, G.STUB)
    loadx(4)
    assert run(5, void=True)[1] == G.STUB
    assert run(6) == (8, G.STUB)
    loadx(7)
    assert run(8) == (0, G.DATA)


def test_rule4_a_refused_load_leaves_the_state_invalid():
    g = _g()
    sim = _sim(g, (G.Fault("cmd", 5, 7),))
    sim.push("S8", G.Frame())
    for _ in sim.execute("lin4[0]", _lin4(sim, "LOADX", seq=5)):
        pass
    for k in range(g.P):
        sim.push(f"S10.{k}", G.Frame())
    for _ in sim.execute("lin4[0]", _lin4(sim, "RUN", seq=6)):
        pass
    assert _status(sim, "lin4[0]") == 8


def test_rule5_a_void_command_answers_0_even_on_a_stub():
    sim = _sim()
    c = G.Cmd("d_norm", 0, "NORM", "ATTN", 0, 0, void=True)
    sim.push("S4", G.Frame(G.STUB))
    sim.push("S36", G.Frame())
    for _ in sim.execute("d_norm[0]", c):
        pass
    assert _status(sim, "d_norm[0]") == 0 and sim.q["S5"][-1].kind == G.STUB


def test_rule8b_an_ack_with_a_status_stubs_d_qkvs_later_frames_only():
    g = _g()
    sim = _sim(g)
    c = G.Cmd("d_qkv", 0, "BUILD", "ATTN", 0, 0)
    sim.push("S16", G.Frame())
    sim.push("S40", G.Frame())
    sim.push("S18.0", G.Frame(G.STUB, 1))
    sim.push("S18.1", G.Frame(words=1))
    for _ in sim.execute("d_qkv[0]", c):
        pass
    assert _status(sim, "d_qkv[0]") == 0
    assert all(f.kind == G.DATA for j in range(g.N_KV) for f in sim.q[f"S17.{j}"])
    assert all(f.kind == G.STUB for f in sim.q["S22.0"] + sim.q["S28"])


def test_rule3_a_void_appender_and_probe_write_nothing():
    for unit, op, ins in (("kv_app", "APPEND", {"S17.0": [G.Frame(words=6)]}),
                          ("d_probe", "TOKEN", {"S32": [G.Frame(words=1)],
                                                "S44.1": [G.Frame(G.STUB, 2, True)]})):
        sim = _sim()
        c = G.Cmd(unit, 0, op, "HEAD", 0, 0, void=True)
        for s, fs in ins.items():
            for f in fs:
                sim.push(s, f)
        for _ in sim.execute(f"{unit}[0]", c):
            pass
        assert sim.writes == [] and not sim.q.get("S19.0")


def test_one_word_stubs_are_detected():
    sim = _sim()
    sim.push("S32", G.Frame(G.STUB, 1))
    sim.push("S44.1", G.Frame(G.STUB, 2, True))    # sb_rw's answer to the stub request
    for _ in sim.execute("d_probe[0]", G.Cmd("d_probe", 0, "TOKEN", "HEAD", 0, 2)):
        pass
    assert _status(sim, "d_probe[0]") == 8 and sim.writes == []


def test_rule2_a_status_is_fixed_at_the_first_output(monkeypatch):
    """A command that reads after its first output (d_qkv's S18, kv_app's S21 have that
    shape): a 3 found before the first output stays 3 although a stub read later would be
    8, which precedes 3; re-evaluating at every step would answer 8."""
    plan = G.plan
    monkeypatch.setattr(G, "plan", lambda g, c: [("in", "A", 1, 2), ("out", "B", 1, 2),
                                                  ("in", "C", 1, 2), ("out", "D", 1, 2)]
                        if c.unit == "x" else plan(g, c))
    G.UNIT_ID.setdefault("x", 99)
    sim = _sim(_g(), (G.Fault("cmd", 3, 3),))
    c = G.Cmd("x", 0, "OP", "ATTN", 0, 0)
    c.seq = 3
    sim.push("A", G.Frame())
    sim.push("C", G.Frame(G.STUB))
    for _ in sim.execute("x[0]", c):
        pass
    assert _status(sim, "x[0]") == 3


def test_rule5_two_faults_in_one_phase_record_the_earlier_issued():
    """a review: an 8 planted at an earlier command and a 3 at a later one of the
    same phase: the earlier-issued is recorded, as ``expected_status`` says."""
    g = _g()
    a = _cmd(g, unit="r_rd", phase="ATTN", step=0, layer=0)       # issued first
    b = _cmd(g, unit="t_rd", phase="ATTN", step=0, layer=0)       # independent, later
    f = (G.Fault("cmd", a, 8), G.Fault("cmd", b, 3))
    r = G.run(g, f)
    assert r.ok and r.status == G.expected_status(g, f) == (8, G.UNIT_ID["r_rd"], 1, 0, 0)


def test_rule7_a_commands_token_beats_an_early_9_of_its_phase():
    g = _g()
    c = _cmd(g, unit="d_anorm", phase="ATTN", step=0, layer=0)
    r = G.run(g, (G.Fault("rmux", 0), G.Fault("cmd", c, 7)))
    assert r.ok and r.status[:2] == (7, G.UNIT_ID["d_anorm"])


def test_rule7_a_9_in_the_routers_end_token_is_recorded():
    g = _g()
    r = G.run(g, (G.Fault("rmux", 0),), early_token=False)
    assert r.finished and r.status[:3] == (9, G.UNIT_ID["attn_rmux"], G.PHASE["END"])


def test_rule9_a_full_length_marked_frame_is_a_stub():
    """A streaming task's stub keeps its words and marks the last (3.9 point 9): its
    consumer answers 8 to it whatever its length."""
    g = _g()
    c = _cmd(g, unit="d_rscale", phase="ATTN", step=0, layer=0)
    sim = _sim(g, (G.Fault("cmd", c, 3),))
    cmd = next(x for x in G.commands(g) if x.seq == c)
    sim.push("S11", G.Frame())
    sim.push("S9", G.Frame(words=1))
    for _ in sim.execute("d_rscale[0]", cmd):
        pass
    out = sim.q["S12"][-1]
    assert out.kind == G.STUB and out.full
    sim.push("S37", G.Frame())
    for _ in sim.execute("d_rope[0]", G.Cmd("d_rope", 0, "ROPE", "ATTN", 0, 0)):
        pass
    assert _status(sim, "d_rope[0]") == 8 and sim.q["S16"][-1].kind == G.STUB


def test_lin4_a_second_loadx_replaces_the_first_and_end_is_one_token():
    """a review: LOADX, LOADX, RUN completes on the second LOADX's codes;
    LOADX, END, LOADX completes; END is one token from lin4 (its stat words reserved)."""
    g = _g()
    sim = _sim(g)
    for k in (0, 1):
        sim.push("S8", G.Frame())
        for _ in sim.execute("lin4[0]", _lin4(sim, "LOADX", seq=k)):
            pass
    for k in range(g.P):
        sim.push(f"S10.{k}", G.Frame())
    for _ in sim.execute("lin4[0]", _lin4(sim, "RUN", seq=2)):
        pass
    assert _status(sim, "lin4[0]") == 0 and sim.q["S11"][-1].kind == G.DATA
    sim.push("cmd:lin4[0]", G.Cmd("lin4", 0, "END", "END", 0, 0))
    sim.push("S8", G.Frame())
    sim.push("cmd:lin4[0]", _lin4(sim, "LOADX", seq=3))
    for _ in sim.unit("lin4[0]"):
        pass
    ends = [t for t in sim.q["done:lin4[0]"] if t.ident[0] == "END"]
    assert len(ends) == 1


def test_lin4_a_late_row_error_is_a_marked_frame():
    """a review: a RUN with a late status 2 writes its S11 frame with the stub
    mark on the last word (a full-length stub); d_rscale answers 8 to it."""
    g = _g()
    c = _cmd(g, unit="lin4", op="RUN", phase="OPROJ", step=0, layer=0)
    r = G.run(g, (G.Fault("cmd", c, 2),))
    assert r.ok and r.status[:2] == (2, G.UNIT_ID["lin4"])
    sim = _sim(g, (G.Fault("cmd", 9, 2),))
    sim.state["lin4[0]"] = True
    for k in range(g.P):
        sim.push(f"S10.{k}", G.Frame())
    for _ in sim.execute("lin4[0]", _lin4(sim, "RUN", seq=9)):
        pass
    out = sim.q["S11"][-1]
    assert out.kind == G.STUB and out.full


# .. two element-task details as built (dk-elem ade4914, the study's design log) .................


def test_argmax_on_status_3_writes_the_stub_word():
    """3.9 point 9 (dk-elem ade4914): ``d_argmax`` on status 3 (a NaN logit) writes
    the S32 stub word and answers 3 (its token's ``value`` 0, as on 8; the model carries no
    values). In a call, ``d_probe TOKEN`` reads the stub and records no token, the status
    word names ``d_argmax``'s 3 and the call ends."""
    g = _g()
    seq = _cmd(g, unit="d_argmax", step=0)
    c = next(x for x in G.commands(g) if x.seq == seq)
    sim = _sim(g, (G.Fault("cmd", seq, 3),))
    sim.push("S15", G.Frame())
    for _ in sim.execute("d_argmax[0]", c):
        pass
    assert _status(sim, "d_argmax[0]") == 3
    assert [(f.kind, f.words) for f in sim.q["S32"]] == [(G.STUB, 1)]
    r = G.run(g, (G.Fault("cmd", seq, 3),))
    assert r.ok and r.status == (3, G.UNIT_ID["d_argmax"], G.PHASE["HEAD"], g.L, 0)
    assert not r.tainted_writes and not [w for w in r.writes if w[1] == "TOKEN"]


def test_norm_judges_its_gain_after_a_non_finite_factor():
    """3.9 point 2 (dk-elem ade4914): a NORM whose factor is non-finite (3) still
    reads its gain frame to ``last`` and judges it; a stub gain makes the answer 8 (8
    before 3), a good gain leaves 3; S5 is a stub either way. In a call the stub gain's
    producer, ``g_rd``, is issued first, so the status word names it whatever ``d_norm``
    answers."""
    g = _g()
    seq = _cmd(g, unit="d_norm", phase="MLP", step=0, layer=0)
    c = next(x for x in G.commands(g) if x.seq == seq)
    for gain, want in ((G.Frame(G.STUB, 1, True), 8), (G.Frame(), 3)):
        sim = _sim(g, (G.Fault("cmd", seq, 3),))
        sim.push("S4", G.Frame())
        sim.push("S36", gain)
        for _ in sim.execute("d_norm[0]", c):
            pass
        assert sim.q["S36"] == [] and _status(sim, "d_norm[0]") == want
        assert [f.kind for f in sim.q["S5"]] == [G.STUB]
    g_seq = _cmd(g, unit="g_rd", phase="MLP", step=0, layer=0)
    r = G.run(g, (G.Fault("cmd", g_seq, 7), G.Fault("cmd", seq, 3)))
    assert r.ok and r.status == (7, G.UNIT_ID["g_rd"], G.PHASE["MLP"], 0, 0)


def test_a_write_client_holds_its_frame_before_its_header():
    """3.10 (dk-mem 05d9d71, the write race): ``sb_rw`` takes one whole request at a
    time, so after a write's header it serves no one until the data come. QCODES' frames
    depend on ``r_rd``'s row through the same master. With ``r_rd`` slow (``late``: it runs
    only when everything else is blocked, a legal timing), a ``d_probe`` that sends its
    header before it holds the frame (``early_header``, the old ``p_wr_sb``) hangs the call;
    one that holds the frame first ends it, as do all of them with every unit on time.
    ``dk_seq``'s status writes hold their word by construction."""
    for name, E in (("toy-B", 1), ("toy-D", 2)):
        for early in (False, True):
            g = _g(name, E=E, probe=2, early_header=early)
            assert G.run(g).ok
            r = G.run(g, late=("r_rd[0]",))
            assert r.ok != early, (name, E, early, r.blocked[:4])
            if early:
                assert "sb_rw" in r.blocked and "r_rd[0]" in r.blocked
    g = _g(probe=2)
    plan = G.plan(g, next(c for c in G.commands(g) if c.op == "QCODES"))
    kinds = [st[-1] if st[1] == "S43.1" else st[1] for st in plan]
    assert kinds[:4] == ["S31", "wr", "wd", "S44.1"] and len(kinds) == 4 * g.N_KV + 1


def test_drain_is_round_by_round():
    """3.9 point 6 as revised (a hang found at l1b only, bounded FIFOs): ``d_qkv DRAIN``
    writes and ``d_anorm DRAIN`` reads stub frame k to every engine in turn before frame
    k + 1, the ATTN order (frame j on engine j % E), so the two ends agree by rule."""
    g = _g("toy-D", E=2)
    for unit, s in (("d_qkv", "S22"), ("d_anorm", "S27")):
        c = G.Cmd(unit, 0, "DRAIN", "END", 0, 0, {"frames": 3})
        assert [st[1] for st in G.plan(g, c)] == [f"{s}.{e}" for _ in range(3) for e in range(2)]
    r = G.run(g, ())
    assert r.ok
    bad = _g("toy-D", E=2, n_steps=2, kv_cap=1)       # status 1: the drain path
    rb = G.run(bad)
    assert rb.ok and rb.status[0] == 1
