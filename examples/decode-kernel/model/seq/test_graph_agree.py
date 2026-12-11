"""The reference sequencer against the kernel study's executable frame-count model of the
call (`model/dk_graph.py`, vendored at the pin): the same commands in the same
order (every unit, instance, opcode, phase, step, layer, probe flag), the VOID flag on the
same commands, and, for a fault at every command, a refused call's scalars, and an engine
request outside its image, the same status word. The model also checks that every task
ends, every FIFO drains and no memory write is tainted (its `problems`)."""

from __future__ import annotations

import pytest

import dk_config
import dk_graph as G
import dk_seq as S
import seq_table as T

CASES = [("toy-B", 2, 0), ("toy-B", 2, 2), ("toy-D", 2, 1)]


def graph(name, steps, probe):
    cfg = S.config(name)
    return cfg, G.Graph.of(dk_config.get(cfg.name), E=cfg.E, n_steps=steps, probe=probe)


def mine(cfg, sc, plants=()):
    r = S.Responder(cfg, list(plants))
    return S.RefSeq(cfg, sc, policy=1).run(r, r.end)


def expand(cfg, res):
    """My command bus as the model's commands: (unit, inst, op, phase, step, layer, probe,
    void), w_rd and kv_app spread to their instances (cmd_fan), END left out."""
    names = [u.name for u in T.units(cfg) if u.commanded]
    inv = {(u, v): k for (u, k), v in T.OPC.items()}
    out = []
    for port, w in res.cmd_bus:
        f = S.cmd_fields(w)
        if f["op"] == T.OP_END:
            continue
        unit = names[port]
        n = T.expr(cfg, {u.name: u for u in T.units(cfg)}[unit].inst)
        ph = {v: k for k, v in T.PH.items()}[f["phase"]]
        for i in range(n):
            out.append((unit, i, inv[(unit, f["op"])], ph, f["step"], f["layer"],
                        bool(f["flags"] & T.FLAG_PROBE), bool(f["flags"] & T.FLAG_VOID)))
    return out


@pytest.mark.parametrize("name,steps,probe", CASES)
def test_same_commands(name, steps, probe):
    cfg, g = graph(name, steps, probe)
    res = mine(cfg, S.Scalars(steps, 7, 5, probe=probe))
    theirs = [(c.unit, c.inst, c.op, c.phase, c.step, c.layer, c.probe, False)
              for c in G.commands(g)]
    assert expand(cfg, res) == theirs
    assert G.problems(g) == []


def fault_cases(cfg, g):
    """(model fault, my plants) for every command of instance 0 with a done token. Code 8
    is left out: a planted 8 is answered by its consumers with 8s of their own, which the
    reference's responder does not model (and at kv_app the model's own expected_status
    disagrees with its run: test_model_finding_kv_app_8)."""
    codes = [2, 3, 5, 6, 7, 9]
    seen: dict = {}
    out = []
    for c in G.commands(g):
        k = seen.get(c.unit, 0)
        if c.inst == 0:
            seen[c.unit] = k + 1
        if c.inst != 0 or c.unit == "w_rd":
            continue
        code = codes[c.seq % len(codes)]
        out.append((G.Fault("cmd", c.seq, code), [S.Plant(c.unit, k, code)]))
    return out


@pytest.mark.parametrize("name,steps,probe", CASES)
def test_same_status_for_every_fault(name, steps, probe):
    cfg, g = graph(name, steps, probe)
    sc = S.Scalars(steps, 7, 5, probe=probe)
    bad = []
    for fault, plants in fault_cases(cfg, g):
        r = G.run(g, (fault,))
        assert G.problems(g, (fault,)) == [], fault
        got = mine(cfg, sc, plants)
        if got.status != G.pack_status(r.status):
            bad.append((fault, hex(got.status), hex(G.pack_status(r.status))))
        # the same commands flagged VOID
        theirs_void = sum(1 for _ in range(r.void_cmds))
        mine_void = sum(1 for x in expand(cfg, got) if x[-1])
        if mine_void != theirs_void:
            bad.append((fault, "void", mine_void, theirs_void))
    assert bad == []


def test_scalars_refused_drains():
    cfg, g = graph("toy-B", 2, 0)
    r = G.run(g, (G.Fault("scalars"),))
    assert G.problems(g, (G.Fault("scalars"),)) == []
    got = mine(cfg, S.Scalars(0, 7, 5, attn_frames=g.frames_per_engine))
    assert got.status == G.pack_status(r.status)
    drains = [S.cmd_fields(w)["a1"] for p, w in got.cmd_bus
              if S.cmd_fields(w)["op"] == T.OPC[("d_qkv", "DRAIN")]]
    assert drains == [g.frames_per_engine] * 2


@pytest.mark.parametrize("n", [0, 3, 5])
def test_rmux_early_token(n):
    """An engine request outside its port's image: attn_rmux's status-9 token at the
    refusal, read at that phase's barrier."""
    cfg, g = graph("toy-D", 2, 0)
    f = G.Fault("rmux", n, inst=0)
    r = G.run(g, (f,))
    assert G.problems(g, (f,)) == []
    ph, s, l = G.engine_phase(g, f)[1:4]
    idx = s * len(T.step_phases(cfg)) + T.step_phases(cfg).index((ph, l))
    got = mine(cfg, S.Scalars(2, 7, 5), [S.Plant("attn_rmux_early", idx, 9)])
    assert got.status == G.pack_status(r.status)


def test_model_finding_kv_app_8():
    """The finding reported at 455e468 (a planted 8 at kv_app's APPEND: the model's run named
    d_qkv, its expected_status kv_app), fixed in the model at b53781a: both name kv_app."""
    cfg, g = graph("toy-B", 2, 2)
    c = next(c for c in G.commands(g) if c.unit == "kv_app" and c.inst == 0)
    f = G.Fault("cmd", c.seq, 8)
    r = G.run(g, (f,))
    assert r.status[1] == G.UNIT_ID["kv_app"]
    assert G.expected_status(g, (f,))[1] == G.UNIT_ID["kv_app"]


@pytest.mark.parametrize("name,steps,probe", [("toy-B", 2, 0), ("toy-D", 2, 1), ("toy-D1", 2, 1)])
def test_same_status_for_two_faults(name, steps, probe):
    """Two independent faults in one call (the kernel's rule at edc092d: the earliest phase
    with a nonzero token, there the first-issued command): 600 seeded pairs of commands with
    done tokens, any codes but 8 (a planted 8 makes its consumers answer, which the
    reference's responder does not model), against the model's run."""
    import random

    cfg, g = graph(name, steps, probe)
    sc = S.Scalars(steps, 7, 5, probe=probe)
    cases = fault_cases(cfg, g)
    rng = random.Random(20261127)
    bad = []
    for _ in range(600):
        (fa, pa), (fb, pb) = rng.sample(cases, 2)
        fa = G.Fault("cmd", fa.n, rng.choice([2, 3, 5, 6, 7]))
        fb = G.Fault("cmd", fb.n, rng.choice([2, 3, 5, 6, 7]))
        pl = [S.Plant(pa[0].unit, pa[0].k, fa.code), S.Plant(pb[0].unit, pb[0].k, fb.code)]
        r = G.run(g, (fa, fb))
        assert G.problems(g, (fa, fb)) == [], (fa, fb)
        got = mine(cfg, sc, pl)
        if got.status != G.pack_status(r.status):
            bad.append((fa, fb, hex(got.status), hex(G.pack_status(r.status))))
    assert bad == []


def test_toyD1_is_toyD_with_one_engine():
    cfg, g = graph("toy-D1", 2, 1)
    assert (cfg.E, g.E, cfg.N_KV) == (1, 1, 2) and g.frames_per_engine == 2 * cfg.L * 2
    res = mine(cfg, S.Scalars(2, 7, 5, probe=1))
    assert res.status == 0


def test_kvwrite_expected_status():
    """An append past kv_bytes (`Fault("kvwrite")`): 5 at kv_app in the model's run and in
    its second reading `expected_status` (the finding of d304ffe, fixed in the kernel at
    721f461), and no problem with the call."""
    cfg, g = graph("toy-D", 3, 1)
    f = (G.Fault("kvwrite", n=1, inst=0),)
    r = G.run(g, f)
    assert r.status[:2] == (5, G.UNIT_ID["kv_app"])
    assert G.expected_status(g, f)[:2] == (5, G.UNIT_ID["kv_app"])
    assert G.problems(g, f) == []


def test_kv_cap_refused_at_start():
    """A call too long for its K/V images (kernel bc5ad25, contract 2.1: pos0 + n_steps >
    kv_cap) is status 1 before any command, as the model's `scalar_refusals`; one position
    of room more and the call runs."""
    cfg, g = graph("toy-D", 3, 1)
    g.pos0, g.kv_cap = 13, 15
    assert G.scalar_refusals(g)
    r = G.run(g, ())
    got = mine(cfg, S.Scalars(3, 13, 5, probe=1, kv_cap=15))
    assert got.status == G.pack_status(r.status) == S.status_word(T.ST_SCALARS, 0, 0, 0, 0)
    g.kv_cap = 16
    assert not G.scalar_refusals(g)
    assert mine(cfg, S.Scalars(3, 13, 5, probe=1, kv_cap=16)).status == 0


@pytest.mark.parametrize("name", ["toy-D", "l1b"])
def test_probed_steps_refused_at_start(name):
    """A probed call of more steps than the dump holds records for is status 1 before any
    command, as the model's `scalar_refusals` (the kernel's `dk_pack.probed_steps_max`: 512
    at every point of the 2026-11-28 map); one step fewer runs; without probes the bound
    is N_STEPS_MAX."""
    cfg = S.config(name)
    kc = dk_config.get(cfg.name)
    for probe in (1, 2):
        most = S.probed_steps_max(cfg)[probe]
        for n, refused in ((most, False), (most + 1, True)):
            g = G.Graph.of(kc, E=cfg.E, n_steps=n, probe=probe)
            assert bool(G.scalar_refusals(g)) is refused
            assert (S.check_scalars(cfg, S.Scalars(n, 0, 5, probe=probe)) == T.ST_SCALARS) \
                is refused
    g = G.Graph.of(kc, E=cfg.E, n_steps=S.N_STEPS_MAX, probe=0)
    assert G.scalar_refusals(g) == []
    assert S.check_scalars(cfg, S.Scalars(S.N_STEPS_MAX, 0, 5)) == T.ST_OK \
        or cfg.MAX_POS < S.N_STEPS_MAX
