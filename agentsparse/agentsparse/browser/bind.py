"""Time tied to structure: which trace signals decide what each diagram element shows at
a cycle.

For every edge of the module's block diagram the binding names the signals of the same
trace that the waveform shows:

- ``h`` handshake: an interface edge whose group holds a valid/ready pair (at the edge's
  source end): it *transfers* in a cycle where both are 1 and *stalls* where valid is 1
  and ready is 0;
- ``q`` qualifier: a group with a valid or enable but no ready: *active* where it is 1;
- ``c`` control: a one-bit connection: *active* where its source is 1;
- ``d`` data: a bus (or a group without a qualifier): *changed* in a cycle where any of
  its source signals takes a new value.

State machines are bound to their register (the current state, and the transition taken
at the end of the cycle); registers and boundary ports to their own signal. The page's
script evaluates the same rules as :func:`structure_at`, which the tests check on a
hand-written trace.
"""

from __future__ import annotations

from typing import Any

from . import wave


def _source_paths(dg: Any, end: tuple[str, str]) -> list[str]:
    """Trace paths of one diagram endpoint: a port, a register, a child's port, or every
    member of an interface row."""
    nid, port = end
    kind, name = nid.split(":", 1)
    if kind == "port":
        if name.startswith("g:"):
            node = next((n for n in dg.nodes if n.id == nid), None)
            return [r.port for r in node.rows] if node else []
        return [port]
    if kind == "reg":
        return [name]
    if kind == "inst":
        node = next((n for n in dg.nodes if n.id == nid), None)
        row = node.row(port) if node else None
        if row is not None and row.members:
            return [f"{name}.{m}" for m in row.members]
        return [f"{name}.{port}"]
    return []


def _edge_binding(dg: Any, e: Any, idx: dict[str, int]) -> list[Any] | None:
    if e.members:  # a bundle: changed when any of its connections changes
        got = [i for m in e.members for p in _source_paths(dg, m.src) if (i := idx.get(p))
               is not None]
        return ["d", *dict.fromkeys(got)] if got else None
    paths = [p for p in _source_paths(dg, e.src) if p in idx]
    if not paths:
        return None
    if e.group or len(paths) > 1:
        valid = next((p for p in paths if p.endswith("valid")), None)
        ready = next((p for p in paths if p.endswith("ready")), None)
        if valid is None:  # the qualifier may be at the other end (a request port)
            other = [p for p in _source_paths(dg, e.dst) if p in idx]
            valid = next((p for p in other if p.endswith("valid")), None)
            ready = ready or next((p for p in other if p.endswith("ready")), None)
        if valid and ready:
            return ["h", idx[valid], idx[ready]]
        qual = valid or next((p for p in paths if wave.QUAL.search(p.split(".")[-1])), None)
        if qual:
            return ["q", idx[qual]]
        return ["d", *[idx[p] for p in paths]]
    p = paths[0]
    if (e.src_width or e.width) <= 1:
        return ["c", idx[p]]
    return ["d", idx[p]]


def binding(md: Any, sig: wave.Signals) -> dict[str, Any]:
    """``{"edges": {edge id: rule}, "fsm": {register: signal}, "regs": {name: signal},
    "ports": {name: signal}}`` for the module's diagrams and State table."""
    idx = sig.index()
    out: dict[str, Any] = {"edges": {}, "fsm": {}, "regs": {}, "ports": {}}
    dg = md.diagram
    if dg is not None:
        for e in dg.edges:
            for x in [e, *e.members]:
                b = _edge_binding(dg, x, idx)
                if b:
                    out["edges"][x.id] = b
    view = md.views[0][1] if md.views else None
    for m, _svg in md.machines:
        if m.register in idx:
            out["fsm"][m.register] = idx[m.register]
    if view is not None:
        for r in view.registers:
            if r.name in idx:
                out["regs"][r.name] = idx[r.name]
        for p in view.ports:
            if p.name in idx:
                out["ports"][p.name] = idx[p.name]
    return out


# ── the rules, evaluated (the page's script does the same) ──────────────────────────────


def values_at(t: wave.TestWave, k: int) -> list[int | str | None]:
    """Every signal's value in cycle ``k`` of a kept window (None in a gap)."""
    if not any(a <= k < b for a, b in t.segs):
        return [None] * len(t.vals)
    return [wave._val(wave.decode_changes(v), k) for v in t.vals]


def edge_state(rule: list[Any], now: list[Any], before: list[Any] | None) -> str:
    """``xfer``, ``stall``, ``on``, ``chg`` or ``""`` for one edge in one cycle."""
    kind = rule[0]
    if kind == "h":
        v, r = now[rule[1]], now[rule[2]]
        if v == 1 and r == 1:
            return "xfer"
        return "stall" if v == 1 else ""
    if kind in ("q", "c"):
        return "on" if now[rule[1]] == 1 else ""
    if before is None:
        return ""
    return "chg" if any(now[i] != before[i] for i in rule[1:]) else ""


def structure_at(mw: wave.ModuleWave, t: wave.TestWave, k: int) -> dict[str, Any]:
    """What the diagrams show at cycle ``k``: each bound edge's state, each state
    machine's current state and the transition it takes, each register's value."""
    now = values_at(t, k)
    before = values_at(t, k - 1) if k > 0 else None
    if before is not None and None in before:
        before = None  # the cycle before is in a gap: no "changed" marks
    nxt = values_at(t, k + 1)
    b = mw.binding
    edges = {eid: s for eid, rule in b["edges"].items() if (s := edge_state(rule, now, before))}
    states = {}
    for reg, i in b["fsm"].items():
        s = mw.signals.sigs[i]
        cur = _state(now[i], s)
        nx = _state(nxt[i], s) if nxt[i] is not None else None
        states[reg] = (cur, nx)
    regs = {name: now[i] for name, i in b["regs"].items()}
    return {"edges": edges, "states": states, "regs": regs}


def _state(v: Any, s: wave.Sig) -> str | None:
    n = wave.decode_value(v) if v is not None else None
    if n is None:
        return None
    return s.states.get(format(n, f"0{s.width}b"))
