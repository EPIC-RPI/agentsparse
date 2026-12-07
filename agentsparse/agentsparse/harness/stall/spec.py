"""The interface description of a generated task (``asp harness stall``): which top ports
form which stream, the clock, the reset, the block-level control, the scalars. Derived
from the top's port list by the naming Vitis HLS and TAPA use, or read from a JSON file a
designer wrote (``--describe`` prints the derived one to start from).

A description (``format`` ``agentsparse-stall-spec/1``)::

    {"top": "pair_top", "clock": "ap_clk",
     "reset": {"port": "ap_rst", "active_low": false},            # or null
     "control": {"style": "ap_ctrl_hs", "start": "ap_start", "done": "ap_done",
                 "ready": "ap_ready", "continue": null},          # or {"style": "none"}
     "streams": [{"name": "a", "dir": "in", "dialect": "ap_fifo", "width": 32,
                  "data": ["a_dout"], "valid": "a_empty_n", "ready": "a_read",
                  "drive": {}}, ...],
     "scalars": [{"name": "groups", "port": "groups", "width": 32}],
     "tie": {"x_ap_vld": 1}, "unused_outputs": ["ap_idle"]}

For an input stream ``valid`` is the task's input (``empty_n``, ``TVALID``) and ``ready``
its output (``read``, ``TREADY``); for an output stream the other way round. ``data`` is
the list of ports that make one stream word, most significant first. ``drive`` names
further task inputs the bench drives from the same stream: ``"data"``, ``"valid"`` or an
integer (TAPA's ``X_peek_dout``/``X_peek_empty_n`` copies of an input, the ``X_peek``
input of an output, held 0).

Refused without a description, because the bench would have to invent a value or would
silently not check one: a stream's occupancy inputs (Vitis HLS ``X_num_data_valid``,
``X_fifo_cap``: a task that calls ``size()`` or ``capacity()``; the bench has no FIFO to
read them from) and scalar results (an output ``X`` with ``X_ap_vld``: a return value or
a pointer argument, which the bench does not compare). In a description the designer
names the values (``drive``) or lists the outputs as unchecked (``unused_outputs``); the
report prints both. Every task output must be placed (a stream, the control, or
``unused_outputs``).

Dialects recognised: TAPA (``X_s_dout/X_s_empty_n/X_s_read`` with ``X_peek_*``;
``X_s_din/X_s_full_n/X_s_write`` with ``X_peek``; read as TAPA only when some stream of
the top has its peek copy, else ``X_s_*`` is the ``ap_fifo`` stream ``X_s``), Vitis HLS ``ap_fifo``
(``X_dout/X_empty_n/X_read``, ``X_din/X_full_n/X_write``), AXI-Stream
(``X_TDATA/X_TVALID/X_TREADY``, a word being ``{TDEST, TID, TUSER, TLAST, TSTRB, TKEEP,
TDATA}`` of the side channels present). Vitis HLS renames a C argument that is a Verilog
keyword (``out`` -> ``out_r``); a stream may be named either way.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ports import Design, Port, StallError

FORMAT = "agentsparse-stall-spec/1"
AXIS_SIDE = ("TDEST", "TID", "TUSER", "TLAST", "TSTRB", "TKEEP")
RESETS = (("ap_rst_n", True), ("ap_rst", False), ("ap_rst_n_inv", False), ("rst_n", True),
          ("aresetn", True), ("ap_resetn", True), ("rst", False), ("reset", False))
CONTROL = ("ap_start", "ap_done", "ap_ready", "ap_idle", "ap_continue")


def _p(ports: dict[str, Port], name: str, direction: str) -> Port | None:
    p = ports.get(name)
    return p if p is not None and p.direction == direction else None


def _stream(name, direction, dialect, data: list[Port], valid, ready, drive=None):
    return {"name": name, "dir": direction, "dialect": dialect,
            "width": sum(p.width for p in data), "data": [p.name for p in data],
            "valid": valid, "ready": ready, "drive": drive or {}}


def _tapa_marked(ports) -> bool:
    """Whether the ports carry TAPA's mark, a peek copy (``X_peek_dout`` beside
    ``X_s_dout``, ``X_peek`` beside ``X_s_din``). Without one, ``X_s_dout`` is a Vitis HLS
    ``ap_fifo`` argument named ``X_s`` (2026-11-29: a C argument ``kv_s`` was read as TAPA
    stream ``kv``, so ``--stream kv_s=...`` was refused)."""
    for name in ports:
        if name.endswith("_s_dout") and f"{name[:-len('_s_dout')]}_peek_dout" in ports:
            return True
        if name.endswith("_s_din") and f"{name[:-len('_s_din')]}_peek" in ports:
            return True
    return False


def _tapa(ports, claim) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not _tapa_marked(ports):
        return out
    for name in sorted(ports):
        if name.endswith("_s_dout") and _p(ports, name, "in"):
            x = name[:-len("_s_dout")]
            e, r = _p(ports, f"{x}_s_empty_n", "in"), _p(ports, f"{x}_s_read", "out")
            if e and r:
                drive = {}
                if _p(ports, f"{x}_peek_dout", "in"):
                    drive[f"{x}_peek_dout"] = "data"
                if _p(ports, f"{x}_peek_empty_n", "in"):
                    drive[f"{x}_peek_empty_n"] = "valid"
                out.append(_stream(x, "in", "tapa", [ports[name]], e.name, r.name, drive))
                claim(name, e.name, r.name, *drive, f"{x}_peek_read")
        elif name.endswith("_s_din") and _p(ports, name, "out"):
            x = name[:-len("_s_din")]
            f, w = _p(ports, f"{x}_s_full_n", "in"), _p(ports, f"{x}_s_write", "out")
            if f and w:
                drive = {f"{x}_peek": 0} if _p(ports, f"{x}_peek", "in") else {}
                out.append(_stream(x, "out", "tapa", [ports[name]], w.name, f.name, drive))
                claim(name, f.name, w.name, *drive)
    return out


def _ap_fifo(ports, claim) -> list[dict[str, Any]]:
    out = []
    for name in sorted(ports):
        if name.endswith("_dout") and _p(ports, name, "in"):
            x = name[:-len("_dout")]
            e, r = _p(ports, f"{x}_empty_n", "in"), _p(ports, f"{x}_read", "out")
            if e and r:
                out.append(_stream(x, "in", "ap_fifo", [ports[name]], e.name, r.name))
                claim(name, e.name, r.name)
        elif name.endswith("_din") and _p(ports, name, "out"):
            x = name[:-len("_din")]
            f, w = _p(ports, f"{x}_full_n", "in"), _p(ports, f"{x}_write", "out")
            if f and w:
                out.append(_stream(x, "out", "ap_fifo", [ports[name]], w.name, f.name))
                claim(name, f.name, w.name)
    return out


def _axis(ports, claim) -> list[dict[str, Any]]:
    out = []
    for name in sorted(ports):
        if not name.endswith("_TDATA"):
            continue
        x = name[:-len("_TDATA")]
        v, r = ports.get(f"{x}_TVALID"), ports.get(f"{x}_TREADY")
        if v is None or r is None:
            continue
        d = "in" if v.direction == "in" else "out"
        data = [ports[f"{x}_{s}"] for s in AXIS_SIDE if f"{x}_{s}" in ports] + [ports[name]]
        out.append(_stream(x, d, "axis", data, v.name, r.name))
        claim(*(p.name for p in data), v.name, r.name)
    return out


def derive(design: Design) -> dict[str, Any]:
    """The description of ``design``'s top from its port names."""
    ports = {p.name: p for p in design.ports}
    bad = [p.name for p in design.ports if p.direction == "inout"]
    if bad:
        raise StallError(f"inout ports are not supported: {', '.join(bad)}")
    claimed: set[str] = set()

    def claim(*names: str) -> None:
        claimed.update(names)

    clock = "ap_clk" if _p(ports, "ap_clk", "in") else None
    if clock is None:
        clocks = [p.name for p in design.ports if p.direction == "in" and p.width == 1
                  and ("clk" in p.name.lower() or "clock" in p.name.lower())]
        if len(clocks) != 1:
            raise StallError(f"no clock found among {design.top}'s ports (ap_clk, or one "
                             "port named *clk*); write a description (--describe, --spec)")
        clock = clocks[0]
    claim(clock)
    reset = next(({"port": n, "active_low": low} for n, low in RESETS
                  if _p(ports, n, "in") and ports[n].width == 1), None)
    if reset:
        claim(reset["port"])
    if _p(ports, "ap_start", "in") and _p(ports, "ap_done", "out"):
        cont = "ap_continue" if _p(ports, "ap_continue", "in") else None
        control = {"style": "ap_ctrl_chain" if cont else "ap_ctrl_hs", "start": "ap_start",
                   "done": "ap_done",
                   "ready": "ap_ready" if _p(ports, "ap_ready", "out") else None,
                   "continue": cont}
        claim(*(c for c in CONTROL if c in ports and c != "ap_idle"))
    else:
        control = {"style": "none"}
    streams = []
    for find in (_tapa, _axis, _ap_fifo):  # TAPA first: its X_s_dout also ends in _dout
        rest = {n: p for n, p in ports.items() if n not in claimed}
        streams += find(rest, claim)
    if not streams:
        raise StallError(f"no stream interface recognised on {design.top} (TAPA, ap_fifo "
                         "or AXI-Stream naming); write a description (--describe, --spec)")
    occupancy = [f"{st['name']}_{suffix}" for st in streams
                 for suffix in ("num_data_valid", "fifo_cap")
                 if f"{st['name']}_{suffix}" in ports and f"{st['name']}_{suffix}" not in claimed]
    if occupancy:
        raise StallError(
            f"the task reads the occupancy of its streams ({', '.join(occupancy)}: size() or "
            "capacity() in the C code); the bench has no FIFO to give a true value. Write a "
            "description with the values to drive (--describe, then each stream's \"drive\"; "
            "--spec)")
    results = sorted({n for p in design.ports if p.direction == "out"
                      and p.name.endswith("_ap_vld") and p.name not in claimed
                      for n in (p.name[:-len("_ap_vld")], p.name) if n in ports},
                     key=[p.name for p in design.ports].index)
    if results:
        raise StallError(
            f"scalar results the bench does not compare: {', '.join(results)} (a return "
            "value or a pointer argument with ap_vld). To run without checking them, list "
            "them in a description's \"unused_outputs\" (--describe, --spec)")
    tie: dict[str, int] = {}
    scalars = []
    for p in design.ports:
        if p.name in claimed or p.direction != "in":
            continue
        if p.name.endswith("_ap_vld") and p.width == 1:
            tie[p.name] = 1  # an ap_vld scalar's valid: held high, its value is constant
        else:
            scalars.append({"name": p.name, "port": p.name, "width": p.width})
    sp = {"streams": streams, "control": control}
    unused = [p.name for p in design.ports if p.direction == "out" and p.name not in placed(sp)]
    return {"format": FORMAT, "top": design.top, "clock": clock, "reset": reset,
            "control": control, "streams": sorted(streams, key=lambda s: (s["dir"],
                                                                          s["name"])),
            "scalars": scalars, "tie": tie, "unused_outputs": unused}


def placed(sp: dict[str, Any]) -> set[str]:
    """The task outputs a description gives a job: streams' data and valid (outputs), their
    ready (inputs), the control's done and ready."""
    out: set[str] = set()
    for st in sp.get("streams", []):
        if st.get("dir") == "out":
            out.update(st.get("data", []))
            out.add(st.get("valid"))
        else:
            out.add(st.get("ready"))
    ctl = sp.get("control") or {}
    out.update(x for x in (ctl.get("done"), ctl.get("ready")) if x)
    return out


def load(path: Path) -> dict[str, Any]:
    try:
        spec = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise StallError(f"cannot read the description {path}: {exc}") from exc
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise StallError(f"{path}: not a description of format {FORMAT}")
    return spec


def check(spec: dict[str, Any], design: Design) -> None:
    """Every port the description names exists with the direction it needs and the
    widths agree; every task input is driven by something."""
    ports = {p.name: p for p in design.ports}
    errs: list[str] = []
    driven: set[str] = set()

    def need(name: Any, direction: str, what: str, width: int | None = None) -> None:
        p = ports.get(str(name))
        if p is None:
            errs.append(f"{what}: no port {name} on {design.top}")
        elif p.direction != direction:
            errs.append(f"{what}: port {name} is an {p.direction}put, expected "
                        f"{direction}put")
        elif width is not None and p.width != width:
            errs.append(f"{what}: port {name} is {p.width} bits, expected {width}")
        if direction == "in":
            driven.add(str(name))

    if spec.get("top") != design.top:
        errs.append(f"description is for top {spec.get('top')}, not {design.top}")
    need(spec.get("clock"), "in", "clock", 1)
    if spec.get("reset"):
        need(spec["reset"].get("port"), "in", "reset", 1)
    ctl = spec.get("control") or {"style": "none"}
    if ctl.get("style") not in ("none", "ap_ctrl_hs", "ap_ctrl_chain", "detached"):
        errs.append(f"control style {ctl.get('style')}: expected none, ap_ctrl_hs, "
                    "ap_ctrl_chain or detached")
    elif ctl["style"] == "detached":  # TAPA's detached task: ap_start held, no done
        need(ctl.get("start"), "in", "control start", 1)
    elif ctl["style"] != "none":
        need(ctl.get("start"), "in", "control start", 1)
        need(ctl.get("done"), "out", "control done", 1)
        if ctl.get("ready"):
            need(ctl["ready"], "out", "control ready", 1)
        if ctl.get("continue"):
            need(ctl["continue"], "in", "control continue", 1)
    names = [s.get("name") for s in spec.get("streams", [])]
    if len(set(names)) != len(names):
        errs.append(f"stream names repeat: {names}")
    for s in spec.get("streams", []):
        what = f"stream {s.get('name')}"
        if s.get("dir") not in ("in", "out"):
            errs.append(f"{what}: dir must be in or out")
            continue
        task_in = "in" if s["dir"] == "in" else "out"
        for d in s.get("data", []):
            need(d, task_in, f"{what} data")
        width = sum(ports[d].width for d in s.get("data", []) if d in ports)
        if s.get("width") != width:
            errs.append(f"{what}: width {s.get('width')} but its data ports make {width}")
        need(s.get("valid"), task_in, f"{what} valid", 1)
        need(s.get("ready"), "out" if s["dir"] == "in" else "in", f"{what} ready", 1)
        for port, how in (s.get("drive") or {}).items():
            need(port, "in", f"{what} drive")
            if how not in ("data", "valid") and not isinstance(how, int):
                errs.append(f"{what} drive {port}: {how!r} is not data, valid or an "
                            "integer")
    for sc in spec.get("scalars", []):
        need(sc.get("port"), "in", f"scalar {sc.get('name')}", sc.get("width"))
    for port in spec.get("tie") or {}:
        need(port, "in", "tie")
    loose = [p.name for p in design.ports if p.direction == "in" and p.name not in driven]
    if loose:
        errs.append(f"task inputs the description does not drive: {', '.join(loose)}")
    known = placed(spec) | set(spec.get("unused_outputs") or [])
    lost = [p.name for p in design.ports if p.direction == "out" and p.name not in known]
    if lost:
        errs.append(f"task outputs the description does not place: {', '.join(lost)} (a "
                    "stream, the control, or unused_outputs to leave them unchecked)")
    if errs:
        raise StallError("the description does not fit the RTL:\n  " + "\n  ".join(errs))


def stream_named(spec: dict[str, Any], name: str) -> dict[str, Any] | None:
    """The stream ``name`` (or ``name_r``: Vitis HLS's rename of a keyword argument)."""
    by = {s["name"]: s for s in spec.get("streams", [])}
    return by.get(name) or by.get(f"{name}_r")


def scalar_named(spec: dict[str, Any], name: str) -> dict[str, Any] | None:
    by = {s["name"]: s for s in spec.get("scalars", [])}
    return by.get(name) or by.get(f"{name}_r")


def detached(sp: dict[str, Any]) -> dict[str, Any]:
    """``sp`` with the control of a task TAPA invokes detached (``invoke<tapa::detach>``):
    ``ap_start`` set after reset and held for good, ``ap_done`` never waited for; the run
    ends after the last output word, as without control (2026-11-27: an exported detached
    task, ``asp export rtl --wrap tapa --detached``, read nothing under the one-call
    bench, which drops ``ap_start`` at ``ap_ready``)."""
    ctl = dict(sp.get("control") or {})
    start = ctl.get("start") or "ap_start"
    left = [c for c in (ctl.get("done"), ctl.get("ready")) if c]  # TAPA leaves them open
    unused = list(sp.get("unused_outputs") or [])
    return {**sp, "control": {"style": "detached", "start": start, "done": None,
                              "ready": None, "continue": None},
            "unused_outputs": unused + [c for c in left if c not in unused]}
