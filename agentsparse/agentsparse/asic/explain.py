"""``asp asic explain``: the worst timing paths of an ASAP7 run, mapped back to the source.

The sign-off script records the worst path of each endpoint group (reg2reg, in2reg,
reg2out, in2out) in ``paths_<corner>_<pre|post>.json``. Its start and end points are
flip-flops named after the registers they implement (``tcl/synth_named.tcl``:
``u_a.cnt_q[3]_reg``), but the logic between them is anonymous after ABC (``_12758_``).
The path is therefore recovered on the RTL side:

1. The design is elaborated and flattened by yosys **without optimisation** (``proc;
   flatten; memory``), so every operator keeps its ``src`` location (``file.sv:41``).
2. The start register bit and the end register bit are found by name; the operators on
   the path are the cells that are both in the fan-out of the start bit and in the fan-in
   of the end register's next-state bit, register to register.
3. Each is reported with its kind, width, file and line and the module it belongs to; the
   gate-level shape (cell count, carry cells) comes from the routed path.

A port end (``in2reg``, ``reg2out``) is followed from or to the port. The operators found
are those on *some* path between the two bits, at RTL granularity (a wide adder is one
operator for all its bits); which one dominates is read from the gate-level cell mix.
Vivado routed paths are not explained (ASAP7 only).
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

from ..hwtools import launch
from ..hwtools.synth import reader_yosys, yosys_reads
from .design import Design

GROUPS = ("reg2reg", "in2reg", "reg2out", "in2out")
SEQ = {"$dff", "$dffe", "$adff", "$adffe", "$sdff", "$sdffe", "$sdffce", "$dffsr",
       "$dffsre", "$aldff", "$aldffe", "$dlatch", "$adlatch", "$sr", "$mem", "$mem_v2"}
KIND = {
    "$add": "add", "$sub": "subtract", "$mul": "multiply", "$div": "divide", "$mod": "modulo",
    "$neg": "negate", "$lt": "compare <", "$le": "compare <=", "$gt": "compare >",
    "$ge": "compare >=", "$eq": "equality ==", "$ne": "inequality !=", "$eqx": "equality ===",
    "$nex": "inequality !==", "$shl": "shift <<", "$shr": "shift >>", "$sshl": "shift <<<",
    "$sshr": "shift >>>", "$shift": "shift", "$shiftx": "indexed select", "$mux": "2:1 mux",
    "$pmux": "parallel mux", "$bmux": "mux", "$and": "AND", "$or": "OR", "$xor": "XOR",
    "$xnor": "XNOR", "$not": "NOT", "$logic_and": "&&", "$logic_or": "||",
    "$logic_not": "!", "$reduce_and": "reduce &", "$reduce_or": "reduce |",
    "$reduce_xor": "reduce ^", "$reduce_bool": "reduce |", "$demux": "demux",
}
# Operators worth naming in the plain-words paragraph (bit-level glue is not).
ARITH = {"$add", "$sub", "$mul", "$div", "$mod", "$neg", "$lt", "$le", "$gt", "$ge", "$eq",
         "$ne", "$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx", "$pmux", "$bmux"}
CARRY = ("FA", "HA", "MAJ")
# Cells whose output bit i depends only on input bit i (and a select): followed bit by bit,
# so a mux over a whole register file does not join every element into one path.
BITWISE = {"$and", "$or", "$xor", "$xnor", "$not", "$mux", "$pmux", "$bwmux", "$_AND_",
           "$_OR_", "$_XOR_", "$_NOT_", "$_MUX_", "$buf", "$pos"}


def flat_rtl(design: Design, yosys: str, *, timeout: int = 900) -> dict[str, Any]:
    """The design flattened at RTL granularity (operators kept, src locations kept), read
    by ``hwtools.synth.yosys_reads`` (``read_slang`` with the site yosys when it holds a
    vendored library cell)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "flat.json"
        reads = yosys_reads(design.sources, design.top, design.include_dirs, defer=True)
        script = (f"{reads}; hierarchy -check -top {design.top}; proc; flatten; memory; "
                  f"opt_clean; write_json {out}")
        proc = launch.yosys(["-q", "-p", script], exe=reader_yosys(design.sources, yosys),
                            timeout=timeout, cwd=design.sources[0].parent)
        if proc.returncode != 0 or not out.is_file():
            text = proc.output if proc.ran else proc.why()
            raise RuntimeError(f"yosys could not flatten the design:\n{text[-1500:]}")
        return json.loads(out.read_text())["modules"][design.top]


def _src(attrs: dict[str, Any]) -> str:
    """``file.sv:41`` from a yosys ``src`` attribute (first location, line only)."""
    src = str(attrs.get("src", "")).split("|")[0]
    m = re.match(r"(.*?):(\d+)", src)
    return f"{Path(m.group(1)).name}:{m.group(2)}" if m else ""


class Graph:
    """Bit-level connectivity of a flat RTL module: cells as nodes between bits."""

    def __init__(self, mod: dict[str, Any]) -> None:
        self.mod = mod
        self.cells = mod["cells"]
        self.drivers: dict[Any, str] = {}  # bit -> cell driving it
        self.loads: dict[Any, list[str]] = {}  # bit -> cells reading it
        for name, c in self.cells.items():
            dirs = c.get("port_directions", {})
            for port, bits in c["connections"].items():
                for b in bits:
                    if isinstance(b, str):
                        continue  # constant
                    if dirs.get(port) == "output":
                        self.drivers[b] = name
                    else:
                        self.loads.setdefault(b, []).append(name)
        self.nets = {n.lstrip("\\"): v for n, v in mod["netnames"].items()}
        self.deps: dict[str, dict[Any, list[Any]]] = {}  # cell -> out bit -> in bits
        for name, c in self.cells.items():
            if c["type"] in BITWISE:
                self.deps[name] = self._bitwise(c)
        self.ports = mod.get("ports", {})

    @staticmethod
    def _bitwise(c: dict[str, Any]) -> dict[Any, list[Any]]:
        con = c["connections"]
        y = con.get("Y", [])
        w = len(y)
        sel = [b for p in ("S",) for b in con.get(p, []) if not isinstance(b, str)]
        out: dict[Any, list[Any]] = {}
        for i, yb in enumerate(y):
            ins = list(sel)
            for p in ("A", "B"):
                bits = con.get(p, [])
                if len(bits) == w:
                    ins.append(bits[i])
                elif w and len(bits) % w == 0 and len(bits) > w:  # $pmux B: one word per case
                    ins += bits[i::w]
                elif len(bits) == 1:
                    ins.append(bits[0])
            out[yb] = [b for b in ins if not isinstance(b, str)]
        return out

    def fanout(self, cell: str, bit: Any) -> list[Any]:
        deps = self.deps.get(cell)
        if deps is None:
            return self.outputs(cell)
        return [o for o, ins in deps.items() if bit in ins]

    def fanin(self, cell: str, bit: Any) -> list[Any]:
        deps = self.deps.get(cell)
        if deps is None or bit not in deps:
            return self.inputs(cell)
        return deps[bit]

    def is_seq(self, cell: str) -> bool:
        return self.cells[cell]["type"] in SEQ

    def outputs(self, cell: str) -> list[Any]:
        c = self.cells[cell]
        dirs = c.get("port_directions", {})
        return [b for p, bits in c["connections"].items() if dirs.get(p) == "output"
                for b in bits if not isinstance(b, str)]

    def inputs(self, cell: str, skip_clock: bool = True) -> list[Any]:
        c = self.cells[cell]
        dirs = c.get("port_directions", {})
        return [b for p, bits in c["connections"].items()
                if dirs.get(p) == "input" and not (skip_clock and p in ("CLK", "C"))
                for b in bits if not isinstance(b, str)]

    def bit(self, name: str) -> tuple[Any, str] | None:
        """The bit of ``name`` (``u.x_q[3]``, ``mem_q[0][95]``, ``busy``) and the net it
        resolved to, or None."""
        cands = [(name, 0)]
        m = re.fullmatch(r"(.*)\[(\d+)\]", name)
        if m:
            cands.insert(0, (m.group(1), int(m.group(2))))
        for net, idx in cands:
            v = self.nets.get(net)
            if v is None:
                continue
            off = int(v.get("offset", 0))
            bits = v["bits"]
            i = (len(bits) - 1 - (idx - off)) if v.get("upto") else idx - off
            if 0 <= i < len(bits) and not isinstance(bits[i], str):
                return bits[i], net
        return None

    def forward(self, start: Any) -> dict[str, int]:
        """Combinational cells reachable from ``start`` (stopping at registers), by depth."""
        seen: dict[str, int] = {}
        bits: set[Any] = {start}
        q: deque[tuple[Any, int]] = deque([(start, 0)])
        while q:
            b, d = q.popleft()
            for cell in self.loads.get(b, []):
                if self.is_seq(cell):
                    continue
                seen.setdefault(cell, d)
                for o in self.fanout(cell, b):
                    if o not in bits:
                        bits.add(o)
                        q.append((o, d + 1))
        return seen

    def backward(self, end: Any) -> set[str]:
        seen: set[str] = set()
        bits: set[Any] = {end}
        q: deque[Any] = deque([end])
        while q:
            b = q.popleft()
            cell = self.drivers.get(b)
            if cell is None or self.is_seq(cell):
                continue
            seen.add(cell)
            for i in self.fanin(cell, b):
                if i not in bits:
                    bits.add(i)
                    q.append(i)
        return seen

    def next_state(self, q_bit: Any) -> Any | None:
        """The D-side bit of the register whose output is ``q_bit``."""
        cell = self.drivers.get(q_bit)
        if cell is None or not self.is_seq(cell):
            return None
        c = self.cells[cell]
        qs = c["connections"].get("Q", [])
        ds = c["connections"].get("D", [])
        if q_bit in qs and len(ds) == len(qs):
            return ds[qs.index(q_bit)]
        return None


def _point(name: str | None) -> str | None:
    """A path point as an RTL name: ``u.x_q[3]_reg`` or ``u.x_q[3]_reg/D`` -> ``u.x_q[3]``;
    a port stays as it is."""
    if not name:
        return None
    name = name.replace("\\", "")
    name = name.rsplit("/", 1)[0] if "/" in name else name
    return name[:-4] if name.endswith("_reg") else name


def _module_of(file_line: str, modules: dict[str, list[tuple[int, str]]]) -> str:
    """The module whose text holds ``file.sv:line`` (the last one starting above it)."""
    name, _, line = file_line.partition(":")
    found = ""
    for start, mod in modules.get(name, []):
        if not line or start <= int(line):
            found = mod
    return found


def modules_by_file(design: Design) -> dict[str, list[tuple[int, str]]]:
    """``{file name: [(first line, module), ...]}`` for the design's sources."""
    out: dict[str, list[tuple[int, str]]] = {}
    for s in design.sources:
        try:
            text = s.read_text(errors="replace")
        except OSError:
            continue
        for m in re.finditer(r"^\s*module\s+(\w+)", text, re.M):
            out.setdefault(s.name, []).append((text.count("\n", 0, m.start()) + 1,
                                               m.group(1)))
    return out


def describe_group(g: Graph, group: str, path: dict[str, Any],
                   mods: dict[str, list[tuple[int, str]]]) -> dict[str, Any]:
    """Map one worst path onto the RTL and say it in words."""
    start_n, end_n = _point(path.get("startpoint")), _point(path.get("endpoint"))
    out: dict[str, Any] = {"group": group, "slack_ps": path.get("slack_ps"),
                           "startpoint": start_n, "endpoint": end_n,
                           "gate_cells": path.get("cells"), "cell_types": path.get("cell_types")}
    sb = g.bit(start_n) if start_n else None
    eb = g.bit(end_n) if end_n else None
    for key, hit, name in (("start", sb, start_n), ("end", eb, end_n)):
        if hit is None:
            out[key] = {"name": name, "found": False}
            continue
        net = g.nets[hit[1]]
        where = _src(net.get("attributes", {}))
        inst = hit[1].rsplit(".", 1)[0] if "." in hit[1] else ""
        if not where and inst:  # a memory word made by memory_map has no src: its scope's
            where = next((_src(v.get("attributes", {})) for n, v in g.nets.items()
                          if n.startswith(inst + ".") and n.count(".") == inst.count(".") + 1
                          and _src(v.get("attributes", {}))), "")
        out[key] = {"name": name, "found": True, "net": hit[1], "src": where,
                    "module": _module_of(where, mods),
                    "instance": hit[1].rsplit(".", 1)[0] if "." in hit[1] else "(top)",
                    "port": hit[1] in g.ports}
    ops: list[dict[str, Any]] = []
    if sb and eb:
        target = eb[0] if group in ("reg2out", "in2out") else g.next_state(eb[0])
        fwd = g.forward(sb[0])
        on = [c for c in g.backward(target) if c in fwd] if target is not None else []
        for c in sorted(on, key=lambda c: fwd[c]):
            cell = g.cells[c]
            t = cell["type"]
            p = cell.get("parameters", {})
            width = max((int(str(p.get(k, "0")), 2) if set(str(p.get(k, ""))) <= {"0", "1"}
                         and p.get(k) else 0) for k in ("Y_WIDTH", "A_WIDTH", "WIDTH"))
            where = _src(cell.get("attributes", {}))
            ops.append({"type": t, "kind": KIND.get(t, t.lstrip("$")), "width": width,
                        "src": where, "module": _module_of(where, mods), "depth": fwd[c]})
        out["target_found"] = target is not None
    out["operators"] = ops
    crossed: list[str] = []
    for m in [out["start"].get("module"), *(o["module"] for o in ops),
              out["end"].get("module")]:
        if m and (not crossed or crossed[-1] != m):
            crossed.append(m)
    out["modules_crossed"] = crossed
    out["text"] = paragraph(out)
    return out


def _named(o: dict[str, Any]) -> str:
    w = f"{o['width']}-bit " if o["width"] > 1 else ""
    return f"{w}{o['kind']} in `{o['src']}`" if o["src"] else f"{w}{o['kind']}"


def paragraph(d: dict[str, Any]) -> str:
    """One plain-words paragraph for one path."""
    s, e = d["start"], d["end"]

    def end_txt(x: dict[str, Any], what: str) -> str:
        if not x.get("found"):
            return f"`{x.get('name')}` (not found in the RTL by name)"
        kind = "port" if x.get("port") else what
        loc = f", {x['module']} `{x['src']}`" if x.get("src") else ""
        return f"{kind} `{x['name']}`{loc}"

    slack = d.get("slack_ps")
    verdict = (f"misses by {-slack:g} ps" if slack is not None and slack < 0 else
               f"has {slack:g} ps of slack" if slack is not None else "")
    text = (f"Worst {d['group']} path {verdict}: from {end_txt(s, 'register')} to "
            f"{end_txt(e, 'register')}.")
    ops = d["operators"]
    big = [o for o in ops if o["type"] in ARITH]
    if big:
        seen, named = set(), []
        for o in big:
            key = (o["kind"], o["src"])
            if key not in seen:
                seen.add(key)
                named.append(_named(o))
        text += " On the way: " + ", then ".join(named[:6]) + \
            (f" and {len(named) - 6} more" if len(named) > 6 else "") + "."
    elif ops:
        text += f" Only bit-level logic between them ({len(ops)} RTL operators)."
    elif s.get("found") and e.get("found"):
        text += " No RTL operator between them (a direct register-to-register move)."
    if len(d["modules_crossed"]) > 1:
        text += " Modules crossed: " + " -> ".join(d["modules_crossed"]) + "."
    types = d.get("cell_types") or {}
    n = d.get("gate_cells") or 0
    carry = sum(v for k, v in types.items() if k.startswith(CARRY))
    if n:
        mix = ", ".join(f"{v} {k}" for k, v in types.items())
        text += f" In gates: {n} cells ({mix})"
        if carry and carry >= 0.25 * n:
            text += f"; {carry} full/half-adder cells in series, a ripple-carry chain"
        text += "."
    return text


def latest_paths(where: Path) -> Path | None:
    found = sorted(Path(where).rglob("paths_*.json"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def explain(design: Design, paths_file: str | Path, *, yosys: str,
            groups: tuple[str, ...] = GROUPS) -> dict[str, Any]:
    data = json.loads(Path(paths_file).read_text())
    g = Graph(flat_rtl(design, yosys))
    mods = modules_by_file(design)
    out = {"paths": str(paths_file), "top": design.top, "groups": []}
    for name in groups:
        if name in data:
            out["groups"].append(describe_group(g, name, data[name], mods))
    return out


def _design_of_paths(design: Design, paths: Path, target: Any,
                     resolve_kw: dict[str, Any]) -> Design:
    """The design point a ``--paths`` file was written at. Paths of the study's baseline
    point explained against the candidate's RTL named the candidate's lines, logic dead at
    the baseline (2026-11-29): when the file sits in the baseline point's directory, the
    baseline point is explained, said; in another point's directory, a warning."""
    from . import design as design_mod
    from . import run

    where = paths.resolve().parents
    if design.root is None or run._default_workdir(design).resolve() in where:
        return design
    if design.role != "baseline":
        try:
            base = design_mod.baseline_point(target, resolve_kw.get("overrides"),
                                             clk_port=resolve_kw.get("clk_port", "clk"))
        except Exception:  # noqa: BLE001 - no study or no baseline: only the warning
            base = None
        if base is not None:
            base.role = "baseline"
            if run._default_workdir(base).resolve() in where:
                print(f"asp asic explain: {paths} is the [baseline] point's: explaining "
                      f"that point ({base.point}), as asp asic --role baseline built it")
                return design_mod.with_library(base)
    print(f"asp asic explain: WARNING {paths} was not written at this point "
          f"({run._default_workdir(design)}): its paths are matched to this point's RTL; "
          "give the --set and --role of the run that wrote it")
    return design


def cli(args: Any, target: Any, kw: dict[str, Any]) -> int:
    from . import platform, run

    plat, why = platform.find()
    if plat is None:
        print(f"asp asic explain: SKIPPED ({why})")
        return 0
    resolve_kw = {k: v for k, v in kw.items()
                  if k in ("top", "include_dirs", "clk_port", "overrides", "variant", "role",
                           "sub_top", "unit")}
    design = run.resolve(target, **resolve_kw)
    from . import design as design_mod

    design = design_mod.with_library(design)
    paths = Path(args.paths) if args.paths else None
    if paths is not None:
        design = _design_of_paths(design, paths, target, resolve_kw)
    if paths is None:
        base = Path(args.workdir).resolve() if args.workdir else run._default_workdir(design)
        paths = latest_paths(base)
        if paths is None:
            print(f"asp asic explain: no paths_*.json under {base}; run asp asic first or "
                  "pass --paths")
            return 2
    groups = GROUPS if args.group == "all" else tuple(args.group.split(","))
    res = explain(design, paths, yosys=plat.yosys, groups=groups)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"paths: {res['paths']}")
    for d in res["groups"]:
        print(f"\n[{d['group']}] {d['text']}")
        for o in d["operators"]:
            if o["type"] in ARITH:
                print(f"    {o['kind']:<16} {o['width']:>4} bits  {o['src']:<28} {o['module']}")
    return 0


__all__ = ["Graph", "describe_group", "explain", "flat_rtl", "latest_paths", "paragraph"]
