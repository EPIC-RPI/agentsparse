"""The engine's golden beside the kernel study's executable definition of the error path,
``model/dk_graph.py`` at the pinned commit (kernel contract 3.9: the model wins over the
prose): random sequences of lin4 commands (LOADX and RUN, void or not, with good or stub
input frames, END between them) run through ``dk_graph``'s own ``lin4`` unit and through
``l4c.decode``; per command the status, and per RUN whether the S11 frame is data or a stub
(``dk_graph``: a stub of any length; here: the frame's last word carries bit 127), must be
equal, with one token a command, one END token an END and every input frame read.

A second RUN on one LOADX is in the sequences: the vector serves one RUN (contract 2.1,
U1), which the kernel's model adopted at c5bdda7 (3.9 point 4: a RUN consumes the vector,
whatever its status or VOID flag), so it answers 8 with a stub in both."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import kernel_frames as K  # noqa: E402
import l4  # noqa: E402
import l4_unit as U  # noqa: E402
import l4c  # noqa: E402


def _graph():
    if K.kernel_root() is None:
        pytest.skip("the kernel study decode-kernel is not beside this study "
                    "(set LIN4_KERNEL_STUDY)")
    root = K.pinned_root()
    if str(root / "model") not in sys.path:
        sys.path.insert(0, str(root / "model"))
    import dk_config
    import dk_graph
    return dk_graph, dk_config


def _beats(ww):
    return [(w, int(i == len(ww) - 1)) for i, w in enumerate(ww)]


def _sequence(rng, n):
    """``(op, void, stub input)``: LOADX, RUN and END in any order (a RUN with no LOADX
    before it and a second RUN on one LOADX included)."""
    out = []
    while len(out) < n:
        r = rng.random()
        if r < 0.1:
            out.append(("END", False, False))
        elif r < 0.5:
            out.append(("LOADX", rng.random() < 0.2, rng.random() < 0.2))
        else:
            out.append(("RUN", rng.random() < 0.2, rng.random() < 0.2))
    return out + [("END", False, False)]


def _by_graph(G, C, seq, nports):
    """Statuses, S11 kinds and END tokens of ``dk_graph``'s lin4 for the sequence."""
    g = G.Graph.of(C.get("toy-B"), E=1, n_steps=1)
    assert g.P == nports
    sim = G._Sim(g, "void", (), True)
    for i, (op, void, stub) in enumerate(seq):
        if op == "LOADX":
            sim.push("S8", G.Frame(G.STUB if stub else G.DATA))
        elif op == "RUN":
            for k in range(g.P):
                sim.push(f"S10.{k}", G.Frame(G.STUB if (stub and k == g.P - 1) else G.DATA))
    status, kinds, ends = [], [], 0
    for i, (op, void, stub) in enumerate(seq):
        if op == "END":                    # the unit's END: one token (its generator ends)
            sim.push("cmd:lin4[0]", G.Cmd("lin4", 0, "END", "END", 0, 0))
            for _ in sim.unit("lin4[0]"):
                pass
            ends += 1
            status.append(None)
            continue
        c = G.Cmd("lin4", 0, op, "ATTN", 0, 0, void=void)
        c.seq = i
        for _ in sim.execute("lin4[0]", c):     # its waits: every frame is there
            pass
        status.append(sim.q["done:lin4[0]"][-1].ident[2])
        if op == "RUN":
            kinds.append(sim.q["S11"][-1].kind)
    toks = sim.q["done:lin4[0]"]
    assert sum(1 for t in toks if t.ident[0] == "END") == ends and len(toks) == len(seq)
    left = {s: len(q) for s, q in sim.q.items() if q and s.startswith(("S8", "S10"))}
    assert not left, left                               # every input frame read
    return status, kinds


@pytest.mark.parametrize("seed", range(12))
def test_decode_follows_dk_graph(seed):
    G, C = _graph()
    rng = random.Random(seed)
    r = U.engine_frames("toyB_qkv", 5, seed=seed)
    nports = len(r["ports"])
    seq = _sequence(rng, 80)
    want_st, want_kind = _by_graph(G, C, seq, nports)
    cw = l4c.cmd_word
    cmds, xs, ws = [], [], []
    for op, void, stub in seq:
        fl = 16 if void else 0
        if op == "END":
            cmds.append(cw(0xFF, 15))
        elif op == "LOADX":
            cmds.append(cw(1, 1, 1, fl, arg0=l4c.x_n(r["xw"])))
            xs.append([l4c.STUB_X] if stub else r["xw"])
        else:
            cmds.append(cw(2, 1, 1, fl, arg1=r["stripe"]))
            ports = [_beats(p) for p in r["ports"]]
            if stub:
                ports[-1] = [(0, 1)]
            ws.append(ports)
    d = l4c.decode(cmds, xs, ws)
    got_st = [None if (t >> 80) & 0xFF == 15 else (t >> 72) & 0xFF for t in d["tokens"]]
    assert got_st == want_st, list(zip(seq, got_st, want_st))
    frames = l4c.split_runs(d["s11"])
    got_kind = [G.STUB if f[-1][0] >> 127 else G.DATA for f in frames]
    assert got_kind == want_kind
    assert any(k == G.DATA for k in got_kind) and any(k == G.STUB for k in got_kind)
    # END's value: the commands since the previous END (dk_graph carries no value)
    ends = [t & l4.mask(64) for t in d["tokens"] if (t >> 80) & 0xFF == 15]
    count, want = 0, []
    for op, *_ in seq:
        if op == "END":
            want.append(count)
            count = 0
        else:
            count += 1
    assert ends == want


def test_the_plan_of_lin4_is_the_engine_streams():
    """``dk_graph.plan``: LOADX reads one S8 frame; RUN reads one S10 frame a port and
    writes one S11 frame; lin4 is a streaming task (a stub keeps its length, marked)."""
    G, C = _graph()
    g = G.Graph.of(C.get("toy-B"), E=1, n_steps=1)
    assert G.plan(g, G.Cmd("lin4", 0, "LOADX", "ATTN", 0, 0)) == [("in", "S8", 1, 2)]
    assert G.plan(g, G.Cmd("lin4", 0, "RUN", "ATTN", 0, 0)) == \
        [("in", f"S10.{k}", 1, 2) for k in range(g.P)] + [("out", "S11", 1, 2)]
    assert "lin4" in G.STREAMING and G.UNIT_ID["lin4"] == l4c.UNIT_LIN4
    assert G.PHASE["END"] == l4c.PHASE_END
