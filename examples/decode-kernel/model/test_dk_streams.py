"""The layout file ``hw/streams.toml`` against its source and against ``dk_graph``.

- The committed file is what ``model/dk_streams.py`` writes (one source).
- The framework's checker accepts it at toy-B, toy-D and l1b (skipped without the framework).
- It agrees with ``dk_graph``, the definition of the error path: the same units and ids; every
  stream a command's plan, an engine, a router or a K/V memory task names exists with that
  producer and consumer, and every stream of the file is named by the model; the streams the
  model treats as one word (stubs detectable only by a mark in the word) are exactly the
  file's one-word marked streams.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import dk_config as C
import dk_graph as G
import dk_streams as L

ROOT = Path(__file__).resolve().parents[1]


def test_the_committed_file_is_generated():
    assert (ROOT / "hw" / "streams.toml").read_text() == L.toml()


@pytest.mark.parametrize("point", list(L.POINTS))
def test_the_framework_accepts_it(point):
    streams = pytest.importorskip("agentsparse.kernel.streams")
    lay = streams.loads((ROOT / "hw" / "streams.toml").read_bytes(), values=L.POINTS[point])
    assert lay is not None


#: the non-commanded tasks of dk_graph and the streams their processes read and write
PROCESSES = {"attn": ({"S22", "S24"}, {"S23", "S27"}), "attn_rmux": ({"S23", "S26"}, {"S24", "S25", "S34"}),
             "kv_mem": ({"S19", "S20", "S25"}, {"S21", "S26", "S35"}),
             # dk_graph's sb_mux is the arbiter and the server together (what the clients
             # see); in the hardware the arbiter takes the clients' streams and the server
             # the link (dk-mem sbsplit), S45 to S48 being inside the pair
             "sb_arb_rd": ({"S41", "S46"}, {"S42", "S45"}), "sb_rd": ({"S45"}, {"S46"}),
             "sb_arb_rw": ({"S43", "S48"}, {"S44", "S47"}), "sb_rw": ({"S47"}, {"S48"})}


def _graph_ends(g):
    """(stream id -> set of producers, set of consumers, set of one-word ids) from dk_graph."""
    prod, cons, one = {}, {}, set()
    cmds = G.commands(g) + [G.Cmd("d_qkv", 0, "DRAIN", "END", 0, 0, {"frames": 1}),
                            G.Cmd("d_anorm", 0, "DRAIN", "END", 0, 0, {"frames": 1})]
    for c in cmds:
        for st in G.plan(g, c):
            if st[0] not in ("in", "out"):
                continue
            sid = st[1].split(".")[0]
            (prod if st[0] == "out" else cons).setdefault(sid, set()).add(c.unit)
            if st[3] == 1:
                one.add(sid)
    for u, (ins, outs) in PROCESSES.items():
        for s in ins:
            cons.setdefault(s, set()).add(u)
        for s in outs:
            prod.setdefault(s, set()).add(u)
    prod.setdefault("S1", set()).add("dk_seq")
    cons.setdefault("S1", set()).update(c.unit for c in cmds)
    prod.setdefault("S2", set()).update(c.unit for c in cmds if c.unit != "w_rd")
    cons.setdefault("S2", set()).add("dk_seq")
    for s in ("S34", "S35", "S44"):
        cons.setdefault(s, set()).add("dk_seq")
    prod.setdefault("S43", set()).add("dk_seq")           # the status block through sb_rw
    for s, us in (("S41", ("e_rd", "g_rd", "t_rd")), ("S43", ("r_rd", "d_probe", "dk_seq"))):
        prod.setdefault(s, set()).update(us)              # every client ends its call (eoc)
    prod.setdefault("S19", set()).add("kv_app")           # kv_app's bursts (execute) and end
    prod.setdefault("S20", set()).add("kv_app")
    cons.setdefault("S21", set()).add("kv_app")
    return prod, cons, one


def _as_set(v):
    return set(v) if isinstance(v, list) else {v}


def test_units_agree_with_the_model():
    assert L.UNIT_ID == {k: v for k, v in G.UNIT_ID.items() if k in L.UNIT_ID}
    # HADQ: d_had (id 20) is dk_graph's float path only; the layout file is the HADQ graph
    assert set(L.UNIT_ID) == {k for k in G.UNIT_ID if k != "x" and not (L.HADQ and k == "d_had")}


@pytest.mark.parametrize("name,E", [("toy-B", 1), ("toy-D", 2), ("l1b", 2)])
def test_streams_agree_with_the_model(name, E):
    g = G.Graph.of(C.get(name), E=E, n_steps=1, probe=2)
    prod, cons, one = _graph_ends(g)
    by_id = {s["id"]: s for s in L.STREAMS if s["id"] != "S11a"}  # S11a is inside lin4
    model_ids = set(prod) | set(cons)
    assert model_ids == set(by_id), (model_ids ^ set(by_id))
    for sid, s in by_id.items():
        assert prod.get(sid, set()) <= _as_set(s["producer"]), (sid, prod.get(sid))
        assert cons.get(sid, set()) <= _as_set(s["consumer"]), (sid, cons.get(sid))
        if sid not in ("S1", "S2"):           # one end each, the file's
            assert prod[sid] == _as_set(s["producer"]) and cons[sid] == _as_set(s["consumer"]), sid
    assert one == set(L.STUB_MARK)           # the one-word streams carry a mark in the word
