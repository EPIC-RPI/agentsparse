"""The task graph ``asp floorplan solve`` places: tasks with their area and memory ports,
and the FIFOs between them. Read from a TAPA work directory (:func:`from_tapa`) or from a
file in this format, which a design without TAPA writes by hand (docs/floorplan.md)::

    {"format": "agentsparse-taskgraph/1", "top": "kernel",
     "tasks": {"load_0": {"module": "load", "area": {"LUT": 900, "FF": 1200, "BRAM": 2,
                                                     "URAM": 0, "DSP": 0},
                          "ports": [{"name": "src", "width": 512}]}},
     "fifos": {"a_to_b": {"from": "load_0", "to": "comp_0", "width": 65, "depth": 2}}}

``ports``: the task's memory-mapped arguments by their name in the connectivity file
(``sp=<kernel>.<name>:HBM[3]``). ``area``: the routed area when a calibration measured the
task (``area_from``: ``routed``), else the HLS estimate (``hls``) or what the file gives.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from pathlib import Path
from typing import Any

from . import FloorplanError
from .platform import RESOURCES

FORMAT = "agentsparse-taskgraph/1"
MMAP_CATS = ("mmap", "async_mmap")


def sanitize(name: str) -> str:
    """TAPA's instance name of an array element: ``x[3]`` -> ``x_3``."""
    m = re.fullmatch(r"(\w+)\[(\d+)\]", name)
    return f"{m[1]}_{m[2]}" if m else name


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv}


def int_expr(text: str) -> int:
    """An integer expression of the generated Verilog (``256 - 0 + 1``): + - * and
    parentheses over integer literals, nothing else."""
    def ev(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise FloorplanError(f"width expression {text!r} is not integer arithmetic")
    return ev(ast.parse(text.strip(), mode="eval"))


FIFO_DECL = re.compile(r"\nfifo\n#\(\n  \.DATA_WIDTH\(([^)\n]*)\),\n.*?\n\)\n(\w+)\n\(", re.S)


def from_tapa(work: str | Path, areas: dict[str, dict[str, int]] | None = None,
              hls_ok: frozenset[str] | set[str] = frozenset()) -> dict[str, Any]:
    """The task graph of a TAPA work directory (``graph.json``, ``report.json``,
    ``hdl/<top>.v``), each task's area the routed one in ``areas`` (from a calibration,
    by instance name) where it is there, else HLS's estimate (its module's total over its
    instance count). A task without a routed area whose HLS estimate is not its own (custom
    RTL, or the size of a stub) is refused unless its module is in ``hls_ok`` (HLS's
    estimate accepted for every instance of it)."""
    work = Path(work)
    if not (work / "graph.json").is_file():
        raise FloorplanError(f"{work}: no graph.json (not a TAPA work directory; a design "
                             "without TAPA gives its task graph as a file: --graph)")
    g = json.loads((work / "graph.json").read_text())
    top = g["top"]
    t = g["tasks"][top]
    rep_file = work / "report.json"
    rep = json.loads(rep_file.read_text())["area"]["breakdown"] if rep_file.is_file() else {}
    top_v = work / "hdl" / f"{top}.v"
    if not top_v.is_file():
        raise FloorplanError(f"{work}: no hdl/{top}.v (run tapa compile first)")
    widths = {m.group(2): int_expr(m.group(1)) for m in FIFO_DECL.finditer(top_v.read_text())}
    port_w = {p["name"]: int(p.get("width", 0)) for p in t.get("ports", [])}
    areas = areas or {}
    custom = custom_rtl(work)
    tasks: dict[str, Any] = {}
    unsized: list[str] = []  # custom RTL, or an HLS estimate the size of a stub
    for name, objs in t["tasks"].items():
        for i, o in enumerate(objs):
            inst = f"{name}_{i}"
            if inst in areas:
                area, src = {k: int(areas[inst].get(k, 0)) for k in RESOURCES}, "routed"
            elif name in custom:
                unsized.append(f"{inst} (custom RTL: {name} in templates_info.json)")
                area, src = dict.fromkeys(RESOURCES, 0), "none"
            elif name in rep:
                hls = rep[name]["area"]["total"]
                cnt = max(1, int(rep[name].get("count", len(objs))))
                area = {"LUT": hls["LUT"] // cnt, "FF": hls["FF"] // cnt,
                        "BRAM": hls["BRAM_18K"] // cnt, "URAM": hls["URAM"] // cnt,
                        "DSP": hls["DSP"] // cnt}
                src = "hls"
                if stub_sized(area) and name not in hls_ok:
                    unsized.append(f"{inst} (HLS estimate {area['LUT']} LUT, {area['FF']} FF: "
                                   "the size of a stub)")
            else:
                raise FloorplanError(f"task {inst}: no routed area and no HLS estimate "
                                     "(report.json)")
            ports = [{"name": sanitize(a["arg"]), "width": port_w.get(a["arg"], 0),
                      "async": a["cat"] == "async_mmap"}
                     for a in o.get("args", {}).values() if a.get("cat") in MMAP_CATS]
            tasks[inst] = {"module": name, "area": area, "area_from": src, "ports": ports}
            if name in custom:
                tasks[inst]["custom_rtl"] = True
    if unsized:
        raise FloorplanError(
            "tasks with no measured area whose HLS estimate is not theirs: "
            + "; ".join(unsized) + ". A custom-RTL task's HLS estimate is its stub's. Give "
            "each its area in --areas (a routed link's tasks.json, the unit's out-of-context "
            "synthesis), as "
            '{"<task>": {"LUT": ..., "FF": ..., "BRAM": ..., "URAM": ..., "DSP": ...}}, '
            "or, for an HLS module that really is this small, accept HLS's estimate for all "
            "its instances with --hls-area <module> (repeatable)")
    fifos: dict[str, Any] = {}
    for fname, f in t.get("fifos", {}).items():
        if "depth" not in f:  # a FIFO of the top's own ports, not between two tasks
            continue
        inst = sanitize(fname)
        if inst not in widths:
            raise FloorplanError(f"FIFO {inst}: no `fifo` instance in hdl/{top}.v")
        fifos[inst] = {"from": f"{f['produced_by'][0]}_{f['produced_by'][1]}",
                       "to": f"{f['consumed_by'][0]}_{f['consumed_by'][1]}",
                       "width": widths[inst], "depth": int(f["depth"])}
    return {"format": FORMAT, "top": top, "tasks": tasks, "fifos": fifos, "from": "tapa"}


def custom_rtl(work: str | Path) -> set[str]:
    """The task modules a TAPA design gives as custom RTL (``templates_info.json``: one
    entry per module whose RTL replaces HLS's)."""
    f = Path(work) / "templates_info.json"
    if not f.is_file():
        return set()
    doc = json.loads(f.read_text() or "{}")
    return set(doc) if isinstance(doc, dict) else set()


# An HLS estimate below these, with no RAM or DSP, is taken for a stub (a custom-RTL task
# substituted at pack time without a templates_info.json entry: HLS sized one 62k-LUT unit
# at 64 LUT and 3 FF).
STUB_LUT, STUB_FF = 256, 256


def stub_sized(area: dict[str, int]) -> bool:
    return (area["LUT"] < STUB_LUT and area["FF"] < STUB_FF and not area["BRAM"]
            and not area["DSP"] and not area["URAM"])


def load(path: str | Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != FORMAT:
        raise FloorplanError(f"{path}: not a task graph (format {doc.get('format')!r}, "
                             f"want {FORMAT!r})")
    check(doc)
    return doc


def check(g: dict[str, Any]) -> None:
    """Every FIFO joins two known tasks; every task has an area of the five resources."""
    for name, t in g["tasks"].items():
        missing = [k for k in RESOURCES if k not in (t.get("area") or {})]
        if missing:
            raise FloorplanError(f"task {name}: area lacks {', '.join(missing)}")
    for name, f in g["fifos"].items():
        for end in ("from", "to"):
            if f.get(end) not in g["tasks"]:
                raise FloorplanError(f"FIFO {name}: {end} {f.get(end)!r} is no task")


def parse_connectivity(text: str) -> dict[str, tuple[str, int]]:
    """``sp=<kernel>.<port>:<MEM>[<i>]`` (or ``[<i>:<j>]``) lines of a v++ connectivity
    file -> ``{port: (MEM, i)}``, the port's name sanitized as TAPA names it."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*sp\s*=\s*([^.\s]+)\.(\S+?):(\w+)\[(\d+)(?::\d+)?\]", line)
        if m:
            out[sanitize(m.group(2))] = (m.group(3), int(m.group(4)))
    return out


def port_budget(conn: dict[str, tuple[str, int]], shell: str | None) -> list[str]:
    """What a connectivity binds past the platform's ports for the kernel's masters (the
    memplan card of the shell's board, ``kernel_ports``: 32 HBM masters on a U280, the HBM
    subsystem's port 0 being the platform's). 2026-11-27: two links bound 38 and more and
    v++ was the first to refuse, minutes in. Shells without a card file are not checked."""
    if not shell or "u280" not in shell.lower():
        return []
    from agentsparse.memplan import card as card_mod

    card = card_mod.load("u280")
    out = []
    for kind, mem in card.memories.items():
        n = sum(1 for cat, _ in conn.values() if cat == kind)
        if mem.kernel_ports and n > mem.kernel_ports:
            out.append(f"the connectivity binds {n} {kind} masters, the platform takes "
                       f"{mem.kernel_ports} ({mem.src.get('kernel_ports', 'card file')}): "
                       "share masters, or move ports to another memory")
    return out


def connectivity_platform(text: str) -> str | None:
    """A ``platform=`` line of a v++ configuration file (the shell), or None."""
    m = re.search(r"^\s*platform\s*=\s*(\S+)", text, re.M)
    return Path(m.group(1)).name.removesuffix(".xpfm") if m else None
