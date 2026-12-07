"""S6 across the hierarchy: no combinational path from a stream's ready input to its valid
or payload outputs, through any child instance.

The design is read by yosys through its slang front end (``read_slang``), flattened
(``prep -flatten``) and written as JSON; the input cone of each output bit is then walked
bit by bit, stopping at flip-flops, latches and synchronous memory reads (an asynchronous
memory read depends on its address, never on its write port). A stream is a ``[stream]``
group of the module's ``Interfaces:`` header (``<x>valid`` / ``<x>ready`` and the rest as
payload); a module whose header is not in the group grammar has its streams paired by
name (``<p>valid`` with ``<p>ready``, which also pairs AXI ``m_axis_tvalid`` /
``m_axis_tready``, and ``<p>VALID`` with ``<p>READY``, a generated AXI master's
``m_axi_gmem_ARVALID`` / ``m_axi_gmem_ARREADY``). Only a stream the module drives (valid
an output, ready an input) is checked; a sink's ready may depend on its valid.

A lint audit's escape E2 (tests/fixtures/lint/snippets): ``out_valid`` gated by
``out_ready`` through a child AND gate passed every check, the name-level graph this
replaces included; on the card it is a hang against any sink whose ready follows valid.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch, site

from .headers import Header, expand, parse_interfaces

_SEQ = re.compile(r"^\$(\w*dff\w*|\w*dlatch\w*|sr|\w*_ff_|ff)$")
_MEM = ("$mem", "$mem_v2", "$memrd", "$memrd_v2")


@dataclass
class Stream:
    label: str
    valid: str
    ready: str
    payload: list[str] = field(default_factory=list)


@dataclass
class Finding:
    module: str
    port: str  # the output that depends on ready (S14: the output concerned)
    ready: str  # S14: the register without reset, or the inputs reached
    via: list[str]  # instances the path goes through
    rule: str = "S6"
    kind: str = "ready"  # ready (S6), resetless, registered (S14)


def streams_of(header: Header, ports: dict[str, str], driven_only: bool = True
               ) -> list[Stream]:
    """The streams module ``ports`` (name -> direction) drives (``driven_only=False``: and
    receives), from its header's ``[stream]`` groups, else paired by name."""
    tag = parse_interfaces(header.value("Interfaces"))
    out: list[Stream] = []
    if tag.style == "grammar":
        expand(tag, list(ports))
        for g in tag.groups:
            if g.kind != "stream":
                continue
            members = g.ports or []
            valid = [p for p in members if p.endswith("valid")]
            ready = [p for p in members if p.endswith("ready")]
            if len(valid) == 1 and len(ready) == 1:
                out.append(Stream(g.label, valid[0], ready[0],
                                  [p for p in members if p not in (valid[0], ready[0])]))
    else:
        for name in ports:
            # lower case, or upper case as generated AXI ports are (m_axi_gmem_ARVALID)
            ready = f"{name[:-5]}ready" if name.endswith("valid") else \
                f"{name[:-5]}READY" if name.endswith("VALID") else None
            if ready and len(name) > 5 and ready in ports:
                out.append(Stream(name[:-5].rstrip("_") or name, name, ready))
    if not driven_only:
        return out
    return [s for s in out if ports.get(s.valid) == "output"
            and ports.get(s.ready) == "input"]


# slang options for generated or third-party Verilog (lint's foreign profile): delays
# (`#1`, Vitis HLS's simulation-only timing), names used before their declaration and
# initial blocks with non-blocking assignments stop slang's elaboration of such code; none
# of them changes a combinational cone or a reset, which is all these checks read
FOREIGN_SLANG = ("--ignore-timing", "--allow-use-before-declare", "--ignore-initial")


def netlist(files: Sequence[Path], top: str, incdirs: Iterable[Path],
            workdir: Path | None = None, libdirs: Iterable[Path] = (),
            relaxed: bool = False) -> dict[str, Any]:
    """``{"ok", "json" or "error"}``: the flattened design of ``top`` as yosys JSON;
    a module the files do not hold is looked for in ``libdirs`` (slang ``-y``);
    ``relaxed``: with :data:`FOREIGN_SLANG`."""
    yosys = site.tool_path("yosys")
    if yosys is None:
        return {"ok": False, "skipped": True, "error": "yosys not found"}
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        out = Path(tmp) / "net.json"
        from agentsparse.hwtools.synth import yosys_reads

        reads = yosys_reads([Path(f).resolve() for f in files], top,
                            [Path(d).resolve() for d in incdirs], slang=True,
                            library_dirs=list(libdirs))
        if relaxed:
            reads = reads.replace("read_slang", "read_slang " + " ".join(FOREIGN_SLANG), 1)
        script = f"{reads}; prep -flatten -top {top}; write_json {out}"
        p = launch.yosys(["-p", script], exe=yosys, timeout=300)  # no -q: slang diagnostics
        if not p.ran:
            return {"ok": False, "error": f"yosys did not finish: {p.why()}"}
        if p.returncode != 0 or not out.is_file():
            lines = (p.stdout + p.stderr).splitlines()
            err = next((ln.strip() for ln in lines if ": error:" in ln),
                       next((ln for ln in lines if "error" in ln.lower()),
                            (p.stderr or p.stdout).strip()[:200]))
            if "No such command" in p.stdout + p.stderr:
                return {"ok": False, "skipped": True, "error": "yosys has no read_slang"}
            return {"ok": False, "error": err}
        return {"ok": True, "json": json.loads(out.read_text())}


def _drivers(mod: dict[str, Any]) -> dict[int, tuple[str, list[int]]]:
    """bit -> (cell name, the bits it depends on combinationally)."""
    out: dict[int, tuple[str, list[int]]] = {}
    for name, cell in mod.get("cells", {}).items():
        typ = cell.get("type", "")
        dirs = cell.get("port_directions", {})
        conns = cell.get("connections", {})
        if _SEQ.match(typ):
            continue  # a register's output starts no combinational path
        if typ in _MEM:
            prm = cell.get("parameters", {})
            clocked = str(prm.get("RD_CLK_ENABLE", prm.get("CLK_ENABLE", "0"))).strip("0") != ""
            if clocked:
                continue
            ins = [b for port in ("RD_ADDR", "RD_EN", "ADDR", "EN")
                   for b in conns.get(port, []) if isinstance(b, int)]
        else:
            ins = [b for port, bits in conns.items() if dirs.get(port) == "input"
                   for b in bits if isinstance(b, int)]
        for port, bits in conns.items():
            if dirs.get(port) == "output":
                for b in bits:
                    if isinstance(b, int):
                        out[b] = (name, ins)
    return out


def depends(mod: dict[str, Any], port: str, on: str) -> list[str] | None:
    """The instances on a combinational path from input ``on`` to output ``port`` of the
    flattened module ``mod`` (``[]`` for a path inside the module itself), or None when
    there is no such path."""
    ports = mod.get("ports", {})
    if port not in ports or on not in ports:
        return None
    target = {b for b in ports[on]["bits"] if isinstance(b, int)}
    drivers = _drivers(mod)
    start = [b for b in ports[port]["bits"] if isinstance(b, int)]
    parent: dict[int, tuple[int | None, str | None]] = {b: (None, None) for b in start}
    todo = list(start)
    hit = None
    while todo and hit is None:
        b = todo.pop()
        if b in target and b not in start:
            hit = b
            break
        if b in target:  # an output wired straight to the input
            hit = b
            break
        drv = drivers.get(b)
        if drv is None:
            continue
        cell, ins = drv
        for i in ins:
            if i not in parent:
                parent[i] = (b, cell)
                todo.append(i)
    if hit is None:
        return None
    # the instance a cell sits in is the deepest one whose wires carry both its input
    # and its output bit (slang names flattened cells anonymously)
    scopes: dict[int, set[str]] = {}
    for n, v in mod.get("netnames", {}).items():
        if not v.get("hide_name"):
            scope = n.rsplit(".", 1)[0] if "." in n else ""
            for bit in v["bits"]:
                if isinstance(bit, int):
                    scopes.setdefault(bit, set()).add(scope)
    insts: list[str] = []
    b: int | None = hit
    while b is not None:  # from the ready input towards the output
        nxt = parent.get(b, (None, None))[0]
        if nxt is not None:
            common = scopes.get(b, set()) & scopes.get(nxt, set())
            inst = max(common, key=lambda x: x.count(".") + bool(x), default="")
            if inst and inst not in insts:
                insts.append(inst)
        b = nxt
    return insts


# a Latency tag that claims registered outputs: "1 cycle (output registered)", "outputs
# registered"; prose naming one registered part ("the room flag is registered") is not
REGISTERED = re.compile(r"cycles?\s*\((?:outputs?\s+)?registered\)|\boutputs?\s+(?:are\s+|"
                        r"is\s+)?registered\b|\bregistered\s+outputs?\b", re.IGNORECASE)
CLOCKS = ("clk", "rst_n")
# The asynchronous controls of yosys's flip-flop cells: $adff/$adffe (ARST), $aldff/$aldffe
# (ALOAD: what read_slang makes of `always_ff @(posedge clk, negedge rst_ni)`), $dffsr,
# $dffsre and $sr (SET, CLR); $sdff's SRST is synchronous and not among them.
ASYNC_PORTS = ("ARST", "ALOAD", "SET", "CLR")


def reaches_inputs(mod: dict[str, Any], port: str) -> set[str]:
    """The input ports (clock and reset aside) in the combinational cone of output
    ``port``."""
    ports = mod.get("ports", {})
    owner = {b: n for n, p in ports.items() if p["direction"] == "input" and n not in CLOCKS
             for b in p["bits"] if isinstance(b, int)}
    drivers = _drivers(mod)
    todo = [b for b in ports[port]["bits"] if isinstance(b, int)]
    seen, hit = set(todo), set()
    while todo:
        b = todo.pop()
        if b in owner:
            hit.add(owner[b])
        for i in (drivers.get(b) or ("", []))[1]:
            if i not in seen:
                seen.add(i)
                todo.append(i)
    return hit


# A reset input of foreign code, by name (lint's foreign profile): ap_rst_n, ap_rst, reset,
# rst_ni, s_axi_aresetn, ARESETN; active low with an `n`, `_n`, `_ni` or `_b` suffix
FOREIGN_RESET = re.compile(r"^(?:\w*_)?(?:a?rst|a?reset)(n|_n|_ni|_b)?$", re.I)


def foreign_resets(ports: dict[str, str]) -> dict[str, int]:
    """``{input port: active level}`` of every input named like a reset (foreign code
    names its reset as it likes; house code's is ``rst_n``)."""
    out = {}
    for name, d in ports.items():
        m = FOREIGN_RESET.match(name)
        if d == "input" and m:
            out[name] = 0 if m.group(1) else 1
    return out


def _flushing(cells: dict[str, Any], has_reset: dict[str, bool],
              cone: Any) -> dict[str, int]:
    """The reset-less registers with no feedback path, each with the clock cycles after
    which its value is defined once its inputs are (foreign profile, S14): a plain
    ``$dff`` (no enable: an enable holds the value, which is feedback) whose next state is
    a function of inputs, reset registers and other such registers only, along no cycle.
    A relay station's ``full_n <= read; empty_n <= write``, its reset tied low, is one;
    a chain of LEVEL stations is defined after LEVEL cycles. Register cell -> cycles."""
    q_cell: dict[int, str] = {}
    for cname, cell in cells.items():
        if _SEQ.match(cell.get("type", "")):
            for b in cell.get("connections", {}).get("Q", []):
                if isinstance(b, int):
                    q_cell[b] = cname
    feeders: dict[str, set[str]] = {}
    for cname, ok in has_reset.items():
        if ok:
            continue
        conns = cells[cname].get("connections", {})
        ins = [b for port, bits in conns.items() if port not in ("Q", "CLK")
               for b in bits if isinstance(b, int)]
        feeders[cname] = {q_cell[b] for b in cone(ins) if b in q_cell}
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def depth(c: str) -> int:  # 0: not flushing
        if c in memo:
            return memo[c]
        if cells[c].get("type") != "$dff" or c in visiting:
            return 0
        visiting.add(c)
        d = 1
        for f in feeders.get(c, ()):
            if has_reset.get(f, True):
                continue
            fd = depth(f)
            if fd == 0:
                d = 0
                break
            d = max(d, fd + 1)
        visiting.discard(c)
        memo[c] = d
        return d

    return {c: d for c in feeders if (d := depth(c)) > 0}


def resetless_control(mod: dict[str, Any], outputs: Iterable[str],
                      resets: dict[str, int] | None = None,
                      flushed: list[tuple[str, str, int]] | None = None
                      ) -> list[tuple[str, str]]:
    """(register, output) for every register without a reset whose output is in the
    combinational cone of one of ``outputs`` (the valid and ready outputs of streams) and
    of no other output: a register that also drives a payload is data (a filter's valid may
    follow its data), and data registers need no reset. A register the output does not
    depend on on the first cycle after reset, because a reset register masks it there
    (``valid = v_q ? (1 << ch_q) : '0``, ``v_q`` reset to 0), is not reported
    (:mod:`.xreset`). ``resets``: the reset inputs and their active levels (default
    ``{"rst_n": 0}``, house style). ``flushed`` (the foreign profile): a register with no
    feedback path (:func:`_flushing`) is not reported but appended there as (register,
    output, cycles until defined)."""
    resets = {"rst_n": 0} if resets is None else resets
    names: dict[int, str] = {}
    for n, v in mod.get("netnames", {}).items():
        if not v.get("hide_name"):
            for b in v["bits"]:
                if isinstance(b, int):
                    names.setdefault(b, n)
    drivers = _drivers(mod)
    ports = mod.get("ports", {})
    rst = {b for r in resets for b in ports.get(r, {}).get("bits", []) if isinstance(b, int)}

    def cone(bits: list[int]) -> set[int]:
        todo, seen = list(bits), set(bits)
        while todo:
            for i in (drivers.get(todo.pop()) or ("", []))[1]:
                if i not in seen:
                    seen.add(i)
                    todo.append(i)
        return seen

    q_of: dict[int, str] = {}
    cell_of: dict[int, str] = {}
    has_reset: dict[str, bool] = {}
    for cname, cell in mod.get("cells", {}).items():
        if not _SEQ.match(cell.get("type", "")):
            continue
        has_reset[cname] = True
        conns = cell.get("connections", {})
        # a register has a reset when rst_n reaches its next state (prep keeps a
        # synchronous reset as a mux in front of D), or when an asynchronous control is
        # connected: read through read_slang, an asynchronous reset is an asynchronous load
        # (`$aldff`, ALOAD), as in the vendored cells' FFARN macros
        ctl = [b for port in ("D", "SRST") for b in conns.get(port, []) if isinstance(b, int)]
        if any(isinstance(b, int) for port in ASYNC_PORTS for b in conns.get(port, [])):
            continue  # reset asynchronously (from rst_n, or a registered reset: S15)
        if rst and cone(ctl) & rst:
            continue
        has_reset[cname] = False
        for b in conns.get("Q", []):
            if isinstance(b, int):
                q_of[b] = names.get(b, "?").split("[")[0]
                cell_of[b] = cname
    controls = list(outputs)
    data_regs: set[str] = set()
    for port, p in ports.items():
        if p["direction"] == "output" and port not in controls:
            data_regs |= {q_of[b] for b in cone([x for x in p["bits"] if isinstance(x, int)])
                          if b in q_of}
    out: list[tuple[str, str]] = []
    for port in controls:
        for b in sorted(cone([x for x in ports[port]["bits"] if isinstance(x, int)])):
            if b in q_of and q_of[b] not in data_regs and (q_of[b], port) not in out:
                out.append((q_of[b], port))
    if out and flushed is not None:
        depth = _flushing(mod.get("cells", {}), has_reset, cone)
        by_name: dict[str, list[int]] = {}
        for b, n in q_of.items():
            by_name.setdefault(n, []).append(depth.get(cell_of[b], 0))
        keep = []
        for reg, port in out:
            ds = by_name.get(reg, [0])
            if min(ds) > 0:  # every bit of it flushes
                flushed.append((reg, port, max(ds)))
            else:
                keep.append((reg, port))
        out = keep
    if not out:
        return out
    from .xreset import after_reset

    try:
        unknown = after_reset(mod, has_reset, names, {port for _, port in out}, resets)
    except Exception:  # noqa: BLE001 - a netlist it cannot read keeps every finding
        return out
    return [(reg, port) for reg, port in out if reg in (unknown.get(port) or ())]


def registered_resets(header: Header, ports: Iterable[str]) -> set[str]:
    """The inputs the header declares registered resets: a port of an ``Interfaces:``
    group whose note says ``registered`` (``reset [level]: rst_ni (registered: ...)``)."""
    tag = parse_interfaces(header.value("Interfaces"))
    if tag.style != "grammar":
        return set()
    expand(tag, list(ports))
    return {p for g in tag.groups if re.search(r"\bregistered\b", g.note or "", re.I)
            for p in g.ports or []}


@dataclass
class AsyncDrive:
    flops: list[str]  # the flip-flops whose asynchronous control this net is
    kind: str  # "input" (an input not declared registered) or "logic"
    what: list[str]  # the input, or the named nets and inputs in the logic's cone


def async_reset_drives(mod: dict[str, Any], registered: set[str]) -> list[AsyncDrive]:
    """S15: every asynchronous reset (or set) pin of a flip-flop must be driven straight by
    a flip-flop output, a constant, or an input in ``registered``; anything else, one
    entry per driving net."""
    names: dict[int, str] = {}
    for n, v in mod.get("netnames", {}).items():
        if not v.get("hide_name"):
            for b in v["bits"]:
                if isinstance(b, int):
                    names.setdefault(b, n)
    ports = mod.get("ports", {})
    inputs = {b: n for n, p in ports.items() if p["direction"] == "input"
              for b in p["bits"] if isinstance(b, int)}
    cells = mod.get("cells", {})
    q_bits = {b for c in cells.values() if _SEQ.match(c.get("type", ""))
              and "CLK" in c.get("connections", {})
              for b in c["connections"].get("Q", []) if isinstance(b, int)}
    drivers = _drivers(mod)
    by_net: dict[int, AsyncDrive] = {}
    for cell in cells.values():
        if not _SEQ.match(cell.get("type", "")):
            continue
        conns = cell.get("connections", {})
        flop = next((names[b].split("[")[0] for b in conns.get("Q", [])
                     if isinstance(b, int) and b in names), "?")
        for port in ASYNC_PORTS:
            for b in conns.get(port, []):
                if not isinstance(b, int) or b in q_bits:
                    continue  # a constant, or a register's output
                if b in inputs:
                    if inputs[b] in registered:
                        continue
                    entry = by_net.setdefault(b, AsyncDrive([], "input", [inputs[b]]))
                else:
                    if b not in by_net:
                        cone_names, todo, seen = set(), [b], {b}
                        while todo:
                            x = todo.pop()
                            if x != b and x in names:
                                cone_names.add(names[x].split("[")[0])
                            if x in inputs or x in q_bits:
                                continue
                            for i in (drivers.get(x) or ("", []))[1]:
                                if i not in seen:
                                    seen.add(i)
                                    todo.append(i)
                        by_net[b] = AsyncDrive([], "logic", sorted(cone_names)[:6])
                    entry = by_net[b]
                if flop not in entry.flops:
                    entry.flops.append(flop)
    return list(by_net.values())


def check_module(files: Sequence[Path], top: str, header: Header,
                 incdirs: Iterable[Path], workdir: Path | None = None,
                 libdirs: Iterable[Path] = (), relaxed: bool = False,
                 internal: Iterable[str] = ()) -> tuple[list[Finding], str | None]:
    """The S6 and S14 findings for module ``top`` and a note when it could not be
    checked (``libdirs``: slang's ``-y`` directories; ``relaxed``: foreign code,
    :data:`FOREIGN_SLANG`, and S14's no-feedback exemption; ``internal``: port prefixes
    whose handshakes are not a bus, :func:`hls_internal_prefixes`: S6 does not pair
    them)."""
    internal = tuple(internal)
    net = netlist(files, top, incdirs, workdir, libdirs, relaxed)
    if not net["ok"]:
        return [], f"S6 (hierarchy) not checked for {top}: {net['error']}"
    mod = net["json"]["modules"].get(top)
    if mod is None:
        return [], f"S6 (hierarchy) not checked for {top}: not in the elaborated design"
    ports = {n: p["direction"] for n, p in mod.get("ports", {}).items()}
    found = []
    for s in streams_of(header, ports):
        if internal and s.valid.startswith(internal):
            found.append(Finding(top, s.valid, s.ready, [], "S6", "internal"))
            continue
        for out in [s.valid, *[p for p in s.payload if ports.get(p) == "output"]]:
            via = depends(mod, out, s.ready)
            if via is not None:
                found.append(Finding(top, out, s.ready, via))
    # S14: control state without a reset (a register in the cone of a valid or ready)
    controls = [p for s in streams_of(header, ports, driven_only=False)
                for p in (s.valid, s.ready) if ports.get(p) == "output"]
    flushed: list[tuple[str, str, int]] | None = [] if relaxed else None
    for reg, port in resetless_control(mod, controls,
                                       foreign_resets(ports) if relaxed else None, flushed):
        found.append(Finding(top, port, reg, [], "S14", "resetless"))
    for reg, port, cycles in flushed or []:
        found.append(Finding(top, port, reg, [str(cycles)], "S14", "flushed"))
    # S15: asynchronous reset pins (the vendored cells') driven by a register only
    for d in async_reset_drives(mod, registered_resets(header, ports)):
        found.append(Finding(top, d.what[0] if d.kind == "input" else "", ", ".join(d.what),
                             d.flops, "S15", d.kind))
    # S14: a Latency tag that says "registered" over an output with a combinational path
    if REGISTERED.search(header.value("Latency")):
        readies = {s.ready for s in streams_of(header, ports, driven_only=False)}
        for name, d in ports.items():
            if d == "output" and name not in readies:
                hit = reaches_inputs(mod, name)
                if hit:
                    found.append(Finding(top, name, ", ".join(sorted(hit)), [], "S14",
                                         "registered"))
    return found, None


# Vitis HLS's AXI master adapter: ``<function>_<bundle>_m_axi`` (its HLS side ``I_*``)
HLS_ADAPTER = re.compile(r"^\w+_m_axi$")


def hls_internal_prefixes(module: str, ports: Iterable[str],
                          instances: dict[str, list[str]]) -> dict[str, str]:
    """The ``m_axi_<bundle>_`` port prefixes of ``module`` that are an HLS pipeline's
    internal handshake, not the bus: the module holds no AXI adapter of the bundle
    (``*_<bundle>_m_axi``) itself, and every module of the design that instantiates it
    does hold one (Vitis HLS wires a loop pipeline's ``m_axi_<bundle>_*`` to its
    function's adapter's ``I_*`` side, through the function's state mux; the adapter
    registers both sides, and the function's own ``m_axi_<bundle>_*`` ports, driven by
    the adapter, stay checked). ``instances``: module -> the module types it
    instantiates (the files given). Returns prefix -> the parent that holds the adapter;
    nothing when the module is no one's child or a parent has no adapter for it."""
    bundles = {m.group(1) for p in ports
               if (m := re.match(r"^m_axi_(\w+?)_(?:AW|W|B|AR|R)(?:VALID|READY)$", p))}
    if not bundles:
        return {}
    parents = [p for p, kids in instances.items() if module in kids]
    if not parents:
        return {}
    def holds(m: str, bundle: str) -> bool:
        return any(HLS_ADAPTER.match(k) and k.endswith(f"_{bundle}_m_axi")
                   for k in instances.get(m, ()))

    out = {}
    for b in sorted(bundles):
        if not holds(module, b) and all(holds(p, b) for p in parents):
            out[f"m_axi_{b}_"] = parents[0]
    return out


def message(f: Finding) -> str:
    if f.rule == "S15":
        flops = f"`{f.via[0]}`" + (f" and {len(f.via) - 1} more flip-flop(s)"
                                   if len(f.via) > 1 else "")
        if f.kind == "input":
            what = (f"input `{f.ready}`, which the header does not declare a registered reset "
                    "(an `Interfaces:` group `reset [level]: " + f.ready + " (registered ...)`)")
        else:
            what = "combinational logic" + (f" (of {f.ready})" if f.ready else "")
        return (f"the asynchronous reset of {flops} is driven by {what} (yosys, flattened): an "
                "asynchronous reset acts between clock edges, so a glitch resets the cell; "
                "drive it from a register: asp_rst_bridge (rst_n in, rst_ni out) in the unit "
                "top, docs/library.md")
    if f.kind == "resetless":
        return (f"register `{f.ready}` has no reset and sets `{f.port}` (yosys, flattened): "
                "after power-up the stream's handshake holds an unknown value until it is "
                "first written; reset control state (data registers may stay reset-less)")
    if f.kind == "registered":
        return (f"`Latency:` says registered, but `{f.port}` depends combinationally on "
                f"{f.ready} (yosys, flattened); register the output or correct the header")
    through = f" through {', '.join(f.via)}" if f.via else ""
    if f.port.lower().endswith("valid"):
        why = ("a sink whose ready follows its valid closes a combinational loop with it (a "
               "hang on the card); drive valid from a register or the inputs only")
    else:
        why = ("the payload changes with ready, so it is not held while valid waits (the "
               "valid/ready contract, AXI-Stream); drive it from a register or the inputs")
    return (f"`{f.port}` depends combinationally on `{f.ready}` of the same stream{through} "
            f"(yosys read_slang, flattened): {why}")
