"""Elaborated structure from yosys: hierarchy, ports, instances, registers and the
connectivity between them, at one parameter point.

Why yosys: ``read_verilog -sv; hierarchy -top; proc`` elaborates generate blocks and
parameters exactly as synthesis does, keeps the hierarchy (no ``flatten``), and
``write_json`` gives a bit-level netlist per module: every child instance with its port
directions and the bit of every connection, every register as one flip-flop cell, every
memory as one ``$mem_v2`` cell. Connectivity is then a graph walk over bit numbers, not a
reading of the source text, so what the page draws is what the tools build. Verilator's
XML also elaborates, but it gives expression trees; tracing which port reaches which would
re-implement a netlister.

Per module the walk yields *edges* between endpoints: the module's ports, its child
instances' ports, its registers (``D``/``EN`` in, ``Q`` out) and its memories. An edge is a
*wire* when the sink bit is the source bit, and *through logic* when it reaches the source
through the module's own combinational cells. Clock and reset pins of flip-flops are not
followed.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FF_TYPES = {
    "$dff", "$dffe", "$sdff", "$sdffe", "$sdffce", "$adff", "$adffe", "$aldff", "$aldffe",
    "$dffsr", "$dffsre", "$ff",
}
LATCH_TYPES = {"$dlatch", "$adlatch", "$dlatchsr", "$sr"}
MEM_TYPES = {"$mem", "$mem_v2"}
FF_DATA_PINS = {"D", "EN", "AD"}  # followed; CLK, SRST, ARST, CE-less resets are not
MEM_IN_PINS = {"WR_ADDR": "wr", "WR_DATA": "wr", "WR_EN": "wr", "RD_ADDR": "rd", "RD_EN": "rd"}
CONST_BITS = {"0", "1", "x", "z"}

# yosys passes: elaborate, turn processes into cells, collect memories, fold resets into
# the flip-flops (so a reset value is a cell parameter), drop what nothing reads.
SCRIPT = ("{read}; hierarchy -check -top {top}; proc; memory_collect; opt_expr; opt_clean; "
          "opt_dff; opt_clean; write_json {out}")


class ElabError(RuntimeError):
    """yosys is missing or rejected the design."""


class ToolMissing(ElabError):
    """yosys is not on this host: a gap (``asp doc`` exits 3), not a failure."""


@dataclass
class Port:
    name: str
    direction: str  # input, output, inout
    width: int
    signed: bool = False


@dataclass
class Instance:
    name: str  # hierarchical within the parent: ``g_topk.u_select``
    module: str  # base module name (``hdlname``)
    key: str  # yosys module key (derived module for a parameterised instance)
    params: dict[str, Any] = field(default_factory=dict)  # values set at the instance
    line: int | None = None
    consts: dict[str, str] = field(default_factory=dict)  # input port -> constant tied
    unused: list[str] = field(default_factory=list)  # output ports nothing reads


@dataclass
class Register:
    name: str  # signal name (``x_q``; ``prod_q`` for an array of registers)
    width: int  # bits per element
    count: int = 1  # elements (an unpacked array is one register of ``count`` elements)
    reset: str | None = None  # reset value as written (``0``, ``'h1f``, ``x``), None: none
    reset_kind: str = "none"  # sync, async, none
    enable: bool = False
    line: int | None = None
    latch: bool = False
    # A typed enum register (hardware-style S7): encoding (MSB-first bits) -> state name,
    # from yosys's ``enum_value_*`` attributes on the wire. Empty for any other register.
    states: dict[str, str] = field(default_factory=dict)


@dataclass
class Memory:
    name: str
    width: int
    depth: int
    line: int | None = None


@dataclass
class Edge:
    src: tuple[str, str]  # (node id, port name)
    dst: tuple[str, str]
    width: int  # sink bits this source reaches
    kind: str  # "wire", "logic", "mixed"


@dataclass
class ModuleView:
    key: str
    name: str
    params: dict[str, Any]
    ports: list[Port]
    instances: list[Instance]
    registers: list[Register]
    memories: list[Memory]
    edges: list[Edge]
    file: str | None = None
    line: int | None = None
    logic_cells: dict[str, int] = field(default_factory=dict)  # combinational cell types
    undriven: list[str] = field(default_factory=list)  # sink ports with undriven bits

    def port(self, name: str) -> Port | None:
        return next((p for p in self.ports if p.name == name), None)

    @property
    def leaf(self) -> bool:
        return not self.instances


@dataclass
class Design:
    top: str  # yosys key of the top
    modules: dict[str, ModuleView]  # yosys key -> view
    tool: str = ""  # yosys version line

    def by_name(self, name: str) -> list[ModuleView]:
        return [m for m in self.modules.values() if m.name == name]

    def parents(self, name: str) -> list[tuple[str, str]]:
        """(parent module name, instance name) of every instance of module ``name``."""
        out = {(m.name, i.name) for m in self.modules.values() for i in m.instances
               if i.module == name}
        return sorted(out)

    def order(self) -> list[str]:
        """Module names top-down, depth first, children in instance order."""
        seen: list[str] = []

        def visit(key: str) -> None:
            mv = self.modules[key]
            if mv.name in seen:
                return
            seen.append(mv.name)
            for inst in mv.instances:
                if inst.key in self.modules:
                    visit(inst.key)

        visit(self.top)
        return seen


# ── running yosys ───────────────────────────────────────────────────────────────────────


def yosys_binary() -> str | None:
    try:
        from agentsparse.hwtools.site import tool_path

        found = tool_path("yosys")
    except Exception:  # site config unreadable: fall back to PATH
        found = None
    return found or shutil.which("yosys")


def run_yosys(sources: list[Path], top: str, include_dirs: list[Path], out: Path,
              defines: dict[str, Any] | None = None, binary: str | None = None) -> str:
    """Elaborate and write the JSON netlist to ``out``; returns yosys's version line."""
    binary = binary or yosys_binary()
    if not binary:
        raise ToolMissing("yosys not found (site config or PATH); `asp doc` needs it to derive "
                        "the structure")
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.synth import yosys_reads

    def read(keep: bool) -> str:
        return yosys_reads([Path(s).resolve() for s in sources], top,
                           [Path(i).resolve() for i in include_dirs],
                           defines={"SYNTHESIS": None, **dict(sorted((defines or {}).items()))},
                           keep_hierarchy=keep)

    # slang (a design with a vendored cell) flattens unless told to keep the hierarchy:
    # a flat top has no instances, so no structure and no instance names to resolve
    script = SCRIPT.format(read=read(True), top=top, out=out)
    proc = launch.yosys(["-q", "-p", script], exe=binary, timeout=600)
    if proc.returncode != 0 and "--keep-hierarchy" in script:  # experimental in slang
        proc = launch.yosys(["-q", "-p", SCRIPT.format(read=read(False), top=top, out=out)],
                            exe=binary, timeout=600)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or proc.why()).strip().splitlines()[-12:])
        raise ElabError(f"yosys could not elaborate {top}:\n{tail}")
    ver = launch.yosys(["-V"], exe=binary, timeout=60)
    return ver.stdout.strip().split(" (")[0]


def elaborate(sources: list[Path], top: str, include_dirs: list[Path], work: Path,
              defines: dict[str, Any] | None = None, root: Path | None = None) -> Design:
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{top}.json"
    tool = run_yosys(sources, top, include_dirs, out, defines)
    data = json.loads(out.read_text())
    design = from_json(data, top, root=root)
    design.tool = tool
    return design


# ── reading the netlist ─────────────────────────────────────────────────────────────────


def _int(v: Any) -> Any:
    """A yosys parameter value: binary strings become ints, other strings stay."""
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v and set(v) <= {"0", "1"}:
        return int(v, 2)
    if isinstance(v, str) and v and set(v) <= {"0", "1", "x", "z"}:
        return v
    return v.strip() if isinstance(v, str) else v


def _src(attrs: dict[str, Any], root: Path | None) -> tuple[str | None, int | None]:
    src = str(attrs.get("src", "")).split("|")[0]
    m = re.match(r"^(.*):(\d+)\.\d+-\d+\.\d+$", src) or re.match(r"^(.*):(\d+)$", src)
    if not m:
        return None, None
    path = m.group(1)
    if root is not None:
        with contextlib.suppress(ValueError):
            path = str(Path(path).resolve().relative_to(root.resolve()))
    return path, int(m.group(2))


def _base_name(key: str, mod: dict[str, Any]) -> str:
    name = mod.get("attributes", {}).get("hdlname")
    if name:
        return str(name).split(" ")[-1]
    if key.startswith("$paramod"):
        return key.split("\\")[1] if "\\" in key else key
    if "$" in key and not key.startswith("$"):  # read_slang --keep-hierarchy: m$top.u_a
        return key.split("$", 1)[0].lstrip("\\")
    return key.lstrip("\\")


def _clean(name: str) -> str:
    return name[1:] if name.startswith("\\") else name


def _reset_text(bits: str, width: int, count: int) -> str:
    """A reset value (MSB-first bit string) as a reader writes it."""
    if not bits:
        return "0"
    elems = [bits[i * width:(i + 1) * width] for i in range(count)] if count > 1 else [bits]
    texts = {_one_value(e) for e in elems}
    return texts.pop() if len(texts) == 1 else "per element"


def _one_value(b: str) -> str:
    if set(b) <= {"x"}:
        return "x"
    if not set(b) <= {"0", "1"}:
        return f"'b{b}"
    v = int(b, 2)
    return str(v) if v < 1024 else f"'h{v:x}"


_ARRAY = re.compile(r"^(?P<base>.+?)\[(?P<i>\d+)\]$")


class _Netnames:
    """Every name each bit carries, and the best name for a set of bits."""

    def __init__(self, mod: dict[str, Any]) -> None:
        self.names: dict[str, list[Any]] = {}
        self.attrs: dict[str, dict[str, Any]] = {}
        self.port_names = set(mod.get("ports", {}))
        self.by_bit: dict[int, list[tuple[str, int]]] = {}
        for raw, n in mod.get("netnames", {}).items():
            name = _clean(raw)
            if name.startswith("$") or n.get("hide_name"):
                continue
            self.names[name] = n["bits"]
            self.attrs[name] = n.get("attributes", {})
            for i, b in enumerate(n["bits"]):
                if isinstance(b, int):
                    self.by_bit.setdefault(b, []).append((name, i))

    def _rank(self, name: str) -> tuple:
        base = _ARRAY.sub(r"\g<base>", name)
        return (not base.endswith("_q"), name in self.port_names, base.endswith("_d"),
                len(name), name)

    def register_name(self, q: list[Any]) -> tuple[str, int, int]:
        """(signal, low bit, high bit) naming the flip-flop outputs ``q``."""
        exact = [n for n, bits in self.names.items() if bits == q]
        if exact:
            best = min(exact, key=self._rank)
            return best, 0, len(q) - 1
        first = q[0] if isinstance(q[0], int) else None
        cands = []
        for name, i in self.by_bit.get(first, []) if first is not None else []:
            bits = self.names[name]
            if bits[i:i + len(q)] == q:
                cands.append((name, i, i + len(q) - 1))
        if cands:
            return min(cands, key=lambda c: (self._rank(c[0]), c[1]))
        return "?", 0, len(q) - 1


def from_json(data: dict[str, Any], top: str, root: Path | None = None) -> Design:
    mods = data.get("modules", {})
    keys = {k: _base_name(k, m) for k, m in mods.items()}
    named = sorted((k for k, v in keys.items() if v == top),
                   key=lambda k: (not _is_top(mods[k]), k))
    if not named:
        raise ElabError(f"the netlist has no module {top!r}")
    views = {k: _module(k, keys[k], m, keys, root) for k, m in sorted(mods.items())}
    for v in views.values():  # hierarchy moves instance parameters into derived modules
        for inst in v.instances:
            if not inst.params and inst.key in views and inst.key.startswith("$paramod"):
                inst.params = dict(views[inst.key].params)
    return Design(top=named[0], modules=views)


def _is_top(mod: dict[str, Any]) -> bool:
    return bool(_int(mod.get("attributes", {}).get("top", 0)))


def _module(key: str, name: str, mod: dict[str, Any], keys: dict[str, str],
            root: Path | None) -> ModuleView:
    attrs = mod.get("attributes", {})
    file, line = _src(attrs, root)
    params = {p: _int(v) for p, v in sorted(mod.get("parameter_default_values", {}).items())}
    ports = []
    for pname, p in mod.get("ports", {}).items():
        ports.append(Port(pname, p["direction"], len(p["bits"]), bool(p.get("signed"))))
    nn = _Netnames(mod)
    cells = mod.get("cells", {})

    # Drivers: which endpoint or combinational cell drives each bit.
    driver: dict[int, tuple] = {}
    for pname, p in mod.get("ports", {}).items():
        if p["direction"] in ("input", "inout"):
            for b in p["bits"]:
                if isinstance(b, int):
                    driver[b] = ("src", f"port:{pname}", pname)
    instances: list[Instance] = []
    reg_cells: dict[str, list[tuple[dict, int, int]]] = {}
    reg_node: dict[str, str] = {}  # cell name -> register node id
    memories: list[Memory] = []
    mem_node: dict[str, str] = {}
    comb: dict[str, dict] = {}
    logic_counts: dict[str, int] = {}
    for cname_raw, c in cells.items():
        cname = _clean(cname_raw)
        ctype = c["type"]
        dirs = c.get("port_directions", {})
        conns = c.get("connections", {})
        if ctype in keys or not ctype.startswith("$"):
            ikey = ctype
            inst = Instance(name=cname, module=keys.get(ikey, _clean(ikey).split("\\")[-1]),
                            key=ikey,
                            params={p: _int(v) for p, v in sorted(c.get("parameters", {})
                                                                 .items())},
                            line=_src(c.get("attributes", {}), root)[1])
            instances.append(inst)
            for port, bits in conns.items():
                if dirs.get(port) == "output":
                    for b in bits:
                        if isinstance(b, int):
                            driver[b] = ("src", f"inst:{cname}", port)
        elif ctype in FF_TYPES or ctype in LATCH_TYPES:
            q = conns.get("Q", [])
            sig, lo, hi = nn.register_name(q)
            reg_cells.setdefault(sig, []).append((c, lo, hi))
            base = _ARRAY.sub(r"\g<base>", sig)
            node = f"reg:{base}"
            reg_node[cname] = node
            for b in q:
                if isinstance(b, int):
                    driver[b] = ("src", node, "q")
        elif ctype in MEM_TYPES:
            p = c.get("parameters", {})
            mname = _clean(str(p.get("MEMID", cname))).lstrip("\\")
            memories.append(Memory(mname, int(_int(p.get("WIDTH", 0)) or 0),
                                   int(_int(p.get("SIZE", 0)) or 0),
                                   _src(c.get("attributes", {}), root)[1]))
            node = f"mem:{mname}"
            mem_node[cname] = node
            for b in conns.get("RD_DATA", []):
                if isinstance(b, int):
                    driver[b] = ("src", node, "rd_data")
        else:
            comb[cname] = c
            logic_counts[ctype] = logic_counts.get(ctype, 0) + 1
            for port, bits in conns.items():
                if dirs.get(port) == "output":
                    for b in bits:
                        if isinstance(b, int):
                            driver[b] = ("comb", cname)

    registers = _registers(reg_cells, nn)

    # Sinks: (node, port) -> bits.
    sinks: list[tuple[str, str, list[Any]]] = []
    for pname, p in mod.get("ports", {}).items():
        if p["direction"] in ("output", "inout"):
            sinks.append((f"port:{pname}", pname, p["bits"]))
    for inst in instances:
        c = cells.get(f"\\{inst.name}") or cells.get(inst.name)
        if c is None:
            continue
        dirs = c.get("port_directions", {})
        for port, bits in c.get("connections", {}).items():
            if dirs.get(port, "input") == "input":
                sinks.append((f"inst:{inst.name}", port, bits))
                if bits and all(isinstance(b, str) for b in bits):
                    inst.consts[port] = _one_value("".join(reversed(bits)))
    for cname_raw, c in cells.items():
        cname = _clean(cname_raw)
        if cname in reg_node:
            for pin in FF_DATA_PINS:
                if pin in c.get("connections", {}):
                    sinks.append((reg_node[cname], "d", c["connections"][pin]))
        elif cname in mem_node:
            for pin, port in MEM_IN_PINS.items():
                if pin in c.get("connections", {}):
                    sinks.append((mem_node[cname], port, c["connections"][pin]))

    # Unused instance outputs.
    read_bits: set[int] = set()
    for _, _, bits in sinks:
        read_bits.update(b for b in bits if isinstance(b, int))
    for c in comb.values():
        for port, bits in c.get("connections", {}).items():
            if c.get("port_directions", {}).get(port) == "input":
                read_bits.update(b for b in bits if isinstance(b, int))
    for inst in instances:
        c = cells.get(f"\\{inst.name}") or cells.get(inst.name) or {}
        for port, bits in c.get("connections", {}).items():
            if c.get("port_directions", {}).get(port) == "output" and not any(
                    isinstance(b, int) and b in read_bits for b in bits):
                inst.unused.append(port)

    edges, undriven = _edges(sinks, driver, comb)
    instances.sort(key=lambda i: (i.line or 0, i.name))
    return ModuleView(key=key, name=name, params=params, ports=ports, instances=instances,
                      registers=registers, memories=sorted(memories, key=lambda m: m.name),
                      edges=edges, file=file, line=line,
                      logic_cells=dict(sorted(logic_counts.items())), undriven=undriven)


def _registers(reg_cells: dict[str, list[tuple[dict, int, int]]], nn: _Netnames
               ) -> list[Register]:
    """One register per signal; ``x_q[3]`` elements of a replaced array fold into one."""
    groups: dict[str, list[tuple[str, dict, int, int]]] = {}
    for sig, parts in reg_cells.items():
        base = _ARRAY.sub(r"\g<base>", sig)
        for c, lo, hi in parts:
            groups.setdefault(base, []).append((sig, c, lo, hi))
    out = []
    for base, parts in groups.items():
        elems = sorted({sig for sig, _, _, _ in parts})
        count = len(elems) if any(_ARRAY.match(s) for s in elems) else 1
        sig0 = elems[0]
        width = len(nn.names.get(sig0, [])) or sum(hi - lo + 1 for s, _, lo, hi in parts
                                                     if s == sig0)
        c0 = parts[0][1]
        ctype = c0["type"]
        p = c0.get("parameters", {})
        latch = ctype in LATCH_TYPES
        if "SRST_VALUE" in p:
            kind, value = "sync", p["SRST_VALUE"]
        elif "ARST_VALUE" in p:
            kind, value = "async", p["ARST_VALUE"]
        else:
            kind, value = "none", None
        reset = None
        if value is not None:
            # Concatenate the reset bits of every part of the first element, MSB first.
            bits_by_lo = sorted(((lo, hi, c.get("parameters", {}).get(
                "SRST_VALUE" if kind == "sync" else "ARST_VALUE", "")) for s, c, lo, hi in parts
                if s == sig0), reverse=True)
            reset = _reset_text("".join(str(v) for _, _, v in bits_by_lo), width, 1)
            if count > 1:
                vals = {_reset_text(str(c.get("parameters", {}).get(
                    "SRST_VALUE" if kind == "sync" else "ARST_VALUE", "")), hi - lo + 1, 1)
                    for _, c, lo, hi in parts}
                reset = vals.pop() if len(vals) == 1 else "per element"
        enable = any("EN" in c.get("connections", {}) for _, c, _, _ in parts)
        lines = [_src(c.get("attributes", {}), None)[1] for _, c, _, _ in parts]
        line = min((x for x in lines if x), default=None)
        states = {}
        for key, val in nn.attrs.get(sig0, {}).items():
            if key.startswith("enum_value_"):
                states[key[len("enum_value_"):]] = str(val).lstrip("\\")
        out.append(Register(base, width, count, reset, kind, enable, line, latch,
                            dict(sorted(states.items()))))
    out.sort(key=lambda r: (r.line or 0, r.name))
    return out


def _edges(sinks: list[tuple[str, str, list[Any]]], driver: dict[int, tuple],
           comb: dict[str, dict]) -> tuple[list[Edge], list[str]]:
    memo: dict[int, frozenset[tuple[str, str]]] = {}
    busy: set[int] = set()

    def reach(bit: int) -> frozenset[tuple[str, str]]:
        """Every endpoint source the bit depends on (directly or through logic)."""
        if bit in memo:
            return memo[bit]
        d = driver.get(bit)
        if d is None or bit in busy:
            return frozenset()
        if d[0] == "src":
            memo[bit] = frozenset({(d[1], d[2])})
            return memo[bit]
        busy.add(bit)
        c = comb[d[1]]
        acc: set[tuple[str, str]] = set()
        for port, bits in c.get("connections", {}).items():
            if c.get("port_directions", {}).get(port) != "input":
                continue
            for b in bits:
                if isinstance(b, int):
                    acc |= reach(b)
        busy.discard(bit)
        memo[bit] = frozenset(acc)
        return memo[bit]

    agg: dict[tuple[tuple[str, str], tuple[str, str]], dict[str, set[int]]] = {}
    undriven: list[str] = []
    for node, port, bits in sinks:
        missing = False
        for i, b in enumerate(bits):
            if not isinstance(b, int):
                continue
            d = driver.get(b)
            if d is None:
                missing = True
                continue
            if d[0] == "src":
                key = ((d[1], d[2]), (node, port))
                agg.setdefault(key, {"wire": set(), "logic": set()})["wire"].add(i)
            else:
                for src in reach(b):
                    key = (src, (node, port))
                    agg.setdefault(key, {"wire": set(), "logic": set()})["logic"].add(i)
        if missing:
            undriven.append(f"{node.split(':', 1)[1]}.{port}" if not node.startswith("port:")
                            else port)
    edges = []
    for (src, dst), kinds in sorted(agg.items()):
        if src[0] == dst[0] and src[0].startswith(("reg:", "mem:")):
            continue  # a register's own next state (hold, count): not drawn
        bits = kinds["wire"] | kinds["logic"]
        kind = "wire" if not kinds["logic"] else "logic" if not kinds["wire"] else "mixed"
        edges.append(Edge(src, dst, len(bits), kind))
    return edges, sorted(set(undriven))
