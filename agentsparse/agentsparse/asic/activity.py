"""Switching activity from simulation, for post-route power.

The OpenROAD/OpenSTA build on this host has no ``read_vcd`` / ``read_saif``, so this
module reads the dump itself: per bit, the number of 0<->1 transitions and the time spent
at 1, under one scope. ``activity_tcl`` writes the script that puts those numbers on the
routed netlist; OpenSTA propagates activity from them through the rest of the logic.

Two sources (``SOURCES``):

- ``rtl``: a dump of the RTL simulation. Names are mapped onto the netlist: input ports
  by name; a register bit ``x_q[3]`` onto the output pin of the flip-flop ``x_q[3]_reg``
  (ORFS synthesis runs with ``tcl/synth_named.tcl``, which names every flip-flop after the
  wire it drives; a ``QN`` output takes the duty complemented); each RAM's ``rd_data``
  onto its macro's read-data pins (``macro_pin_map``); any other name onto the driver of
  the net of that name. The script reports the **coverage**: annotated seeds (input
  ports, sequential cells, macro output pins) over all seeds. Below ``ANNOTATED_MIN`` a
  run is not called activity-annotated.
- ``gate``: a SAIF of a simulation of the routed netlist itself (``asic.gatesim``), so
  every net has its own number; coverage is annotated nets over nets with a driver.

Units (measured): activity is transitions per clock period, toggles / simulated clock
cycles, with the cycles counted on the clock signal of the dump. Duty is the fraction of
simulated time a bit is 1.

Dumping a VCD from a study's cocotb + Verilator run: ``make VERILATOR_TRACE=1`` in the
testbench directory (cocotb adds ``--trace``; ``dump.vcd`` lands in that directory), or
``cocotb_dump(tb_dir)``; both raise Verilator's array limits (``TRACE_ARGS``).
``--trace-fst`` dumps (the template's ``WAVES=1``) are FST, not VCD; convert with
``fst2vcd`` or rebuild with VERILATOR_TRACE=1.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..hwtools import launch
from ..hwtools.site import subprocess_env


@dataclass
class Activity:
    """Per-bit toggles and time at 1 under one scope, plus the window they cover."""

    scope: str
    duration: float  # dump time units
    cycles: float  # clock cycles in the window
    toggles: dict[str, int] = field(default_factory=dict)
    high: dict[str, float] = field(default_factory=dict)
    clock: str = "clk"

    def rate(self, name: str) -> float:
        return self.toggles.get(name, 0) / self.cycles if self.cycles else 0.0

    def duty(self, name: str) -> float:
        return self.high.get(name, 0.0) / self.duration if self.duration else 0.0


def _bits(ref: str, size: int, rng: str | None) -> list[str]:
    """Bit names of a VCD var, MSB first (the order of a vector value string)."""
    if rng is None:
        return [ref] if size == 1 else [f"{ref}[{i}]" for i in range(size - 1, -1, -1)]
    m = re.fullmatch(r"\[(-?\d+)(?::(-?\d+))?\]", rng.replace(" ", ""))
    if not m:
        return [ref] if size == 1 else [f"{ref}[{i}]" for i in range(size - 1, -1, -1)]
    msb = int(m.group(1))
    lsb = int(m.group(2)) if m.group(2) is not None else msb
    step = -1 if msb >= lsb else 1
    return [f"{ref}[{i}]" for i in range(msb, lsb + step, step)]


def _tokens(path: Path) -> Iterator[str]:
    with open(path, errors="replace") as fh:
        for line in fh:
            yield from line.split()


def parse_vcd(path: str | Path, scope: str, *, clock: str = "clk") -> Activity:
    """Toggle counts and time at 1 for every bit under ``scope`` (dotted, e.g.
    ``sparsify_unit`` or ``top.dut``). Sub-scopes are named ``sub.signal`` relative to
    ``scope``, the way a flattened netlist names them."""
    path = Path(path)
    want = scope.split(".") if scope else []
    stack: list[str] = []
    ids: dict[str, list[tuple[str, list[str]]]] = {}  # id -> [(rel path, bit names)]
    tok = _tokens(path)
    for t in tok:
        if t == "$scope":
            next(tok)
            stack.append(next(tok))
        elif t == "$upscope":
            if stack:
                stack.pop()
        elif t == "$var":
            _kind, size, ident, ref = next(tok), int(next(tok)), next(tok), next(tok)
            rest = next(tok)
            rng = None
            if rest != "$end":
                rng = rest
                while next(tok) != "$end":
                    pass
            embedded = re.fullmatch(r"(.+?)(\[[-\d:]+\])", ref)
            if embedded and rng is None:  # some writers glue the range to the name
                ref, rng = embedded.group(1), embedded.group(2)
            if stack[: len(want)] == want:
                rel = ".".join([*stack[len(want):], ref])
                ids.setdefault(ident, []).append((rel, _bits(rel, size, rng)))
        elif t == "$enddefinitions":
            next(tok)
            break
    if not ids:
        raise ValueError(f"{path}: no signals under scope {scope!r}")
    clock_ids = [i for i, vs in ids.items() if any(rel == clock for rel, _ in vs)]
    if not clock_ids:
        raise ValueError(f"{path}: no clock signal {clock!r} directly under scope {scope!r}")

    value: dict[str, str] = {}
    since: dict[str, float] = {}
    toggles: dict[str, list[int]] = {i: [0] * len(vs[0][1]) for i, vs in ids.items()}
    high: dict[str, list[float]] = {i: [0.0] * len(vs[0][1]) for i, vs in ids.items()}
    t0: float | None = None
    now = 0.0

    def change(ident: str, new: str) -> None:
        width = len(toggles[ident])
        if len(new) < width:  # VCD left-extends with 0, or with x/z when the MSB is x/z
            pad = new[0] if new[0] in "xXzZ" else "0"
            new = pad * (width - len(new)) + new
        new = new[-width:]
        old = value.get(ident)
        if old is not None:
            dt = now - since[ident]
            hi, tg = high[ident], toggles[ident]
            for b in range(width):
                if old[b] == "1":
                    hi[b] += dt
                if old[b] != new[b] and old[b] in "01" and new[b] in "01":
                    tg[b] += 1
        value[ident] = new
        since[ident] = now

    for t in tok:
        c = t[0]
        if c == "#":
            now = float(t[1:])
            if t0 is None:
                t0 = now
        elif c in "01xXzZ" and len(t) > 1:
            if t[1:] in ids:
                change(t[1:], c.lower())
        elif c in "bB":
            ident = next(tok)
            if ident in ids:
                change(ident, t[1:].lower())
        elif c in "rR":
            next(tok)
    end = now
    for ident, val in value.items():  # close the last interval
        dt = end - since[ident]
        for b in range(len(val)):
            if val[b] == "1":
                high[ident][b] += dt
    act = Activity(scope=scope, duration=end - (t0 or 0.0), cycles=0.0, clock=clock)
    for ident, vs in ids.items():
        for _rel, bits in vs:
            for b, name in enumerate(bits):
                act.toggles[name] = toggles[ident][b]
                act.high[name] = high[ident][b]
    act.cycles = act.toggles.get(clock, 0) / 2
    if not act.cycles:
        raise ValueError(f"{path}: clock {clock!r} never toggles under scope {scope!r}")
    return act


def _sexpr(text: str) -> list:
    tokens = re.findall(r"\(|\)|\"[^\"]*\"|[^\s()]+", text)
    stack: list[list] = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(t)
    return stack[0]


def _saif_name(raw: str) -> str:
    return raw.replace("\\", "")


def parse_saif(path: str | Path, scope: str, *, clock: str = "clk",
               max_depth: int | None = None) -> Activity:
    """The same quantities from a SAIF file (``TC`` toggle count, ``T1`` time at 1).
    ``max_depth=0`` keeps only the nets of ``scope`` itself (a flat netlist's nets, not
    the pins inside its cell instances)."""
    path = Path(path)
    tree = _sexpr(path.read_text(errors="replace"))
    saif = next((n for n in tree if isinstance(n, list) and n and n[0] == "SAIFILE"), None)
    if saif is None:
        raise ValueError(f"{path}: not a SAIF file")
    duration = 0.0
    for node in saif:
        if isinstance(node, list) and node and node[0] == "DURATION":
            duration = float(node[1])
    want = scope.split(".") if scope else []
    act = Activity(scope=scope, duration=duration, cycles=0.0, clock=clock)

    def walk(node: list, path_: list[str]) -> None:
        for child in node:
            if not isinstance(child, list) or not child:
                continue
            if child[0] == "INSTANCE":
                name = _saif_name(child[1]) if len(child) > 1 and isinstance(child[1], str) \
                    else ""
                walk(child, [*path_, name])
            elif child[0] == "NET" and path_[: len(want)] == want and (
                    max_depth is None or len(path_) - len(want) <= max_depth):
                prefix = ".".join(path_[len(want):])
                for net in child[1:]:
                    if not isinstance(net, list) or not net:
                        continue
                    name = _saif_name(net[0])
                    full = f"{prefix}.{name}" if prefix else name
                    fields = {f[0]: f[1] for f in net[1:] if isinstance(f, list) and len(f) > 1}
                    act.toggles[full] = int(float(fields.get("TC", 0)))
                    act.high[full] = float(fields.get("T1", 0))

    walk(saif, [])
    if not act.toggles:
        raise ValueError(f"{path}: no nets under scope {scope!r}")
    act.cycles = act.toggles.get(clock, 0) / 2
    if not act.cycles:
        raise ValueError(f"{path}: clock {clock!r} never toggles under scope {scope!r}")
    return act


def load(path: str | Path, scope: str, *, clock: str = "clk") -> Activity:
    p = Path(path)
    if p.suffix.lower() == ".saif":
        return parse_saif(p, scope, clock=clock)
    if p.suffix.lower() == ".fst":
        raise ValueError(f"{p}: FST is not read; dump VCD (make VERILATOR_TRACE=1) or "
                         "convert with fst2vcd")
    return parse_vcd(p, scope, clock=clock)


# Seeds counted for the RTL coverage: input ports (clocks excluded), sequential cells and
# macro output pins. A run is called activity-annotated only at or above this fraction;
# below it the record is estimated and says "PARTIALLY annotated".
ANNOTATED_MIN = 0.90
SOURCES = ("rtl", "gate")

TCL_PROCS = """\
# GENERATED by agentsparse.asic.activity: switching activity from simulation.
# Pitfall (measured, OpenROAD f12e2f4): set_power_activity -pins applies only to pins whose
# direction is input, so activity on a driver (output) pin given that way is silently
# dropped; sta::set_power_pin_activity on the pin object is used instead.
proc asp_norm {s} { return [string map [list "\\\\" ""] $s] }
proc asp_read {file} {
  set d [dict create]
  set fh [open $file r]
  while {[gets $fh line] >= 0} {
    set f [split $line " "]
    if {[llength $f] == 3} { dict set d [lindex $f 2] [list [lindex $f 0] [lindex $f 1]] }
  }
  close $fh
  return $d
}
proc asp_clock_ports {} {
  set out {}
  foreach clk [all_clocks] {
    foreach src [get_property $clk sources] { lappend out [asp_norm [get_full_name $src]] }
  }
  return $out
}
proc asp_drive_pins {net} {
  set out {}
  foreach pin [get_pins -quiet -of_objects $net] {
    if {[get_property $pin direction] eq "output"} { lappend out $pin }
  }
  return $out
}
proc asp_set_out {pin a d} {
  # a QN output carries the complement of the stored value: same toggles, duty inverted
  if {[string match *N [get_property $pin lib_pin_name]]} { set d [expr {1.0 - $d}] }
  sta::set_power_pin_activity $pin $a $d
}
proc asp_report {key value} { puts "ASP $key $value" }

# RTL names onto the netlist: input ports by name, a register "x[3]" onto the output pin
# of the flip-flop "x[3]_reg" (tcl/synth_named.tcl), RAM outputs onto the macro pins of
# the map file, then any other name onto the driver of the net of that name.
proc asp_annotate_rtl {file mapfile} {
  set act [asp_read $file]
  set used [dict create]
  set clocks [asp_clock_ports]
  set in_tot 0; set in_hit 0
  foreach port [all_inputs] {
    set n [asp_norm [get_full_name $port]]
    if {[lsearch -exact $clocks $n] >= 0} { continue }
    incr in_tot
    if {[dict exists $act $n]} {
      lassign [dict get $act $n] a d
      sta::set_power_input_port_activity $port $a $d
      incr in_hit; dict set used $n 1
    }
  }
  set reg_tot 0; set reg_hit 0
  foreach inst [get_cells *] {
    if {![regexp {^(DFF|DHL|DLL|SDF)} [get_property $inst ref_name]]} { continue }
    incr reg_tot
    set n [asp_norm [get_full_name $inst]]
    if {![string match *_reg $n]} { continue }
    set base [string range $n 0 end-4]
    if {![dict exists $act $base]} { continue }
    lassign [dict get $act $base] a d
    foreach pin [get_pins -of_objects $inst] {
      if {[get_property $pin direction] eq "output"} { asp_set_out $pin $a $d }
    }
    incr reg_hit; dict set used $base 1
  }
  set mac_tot 0; set mac_hit 0
  if {$mapfile ne ""} {
    set fh [open $mapfile r]
    while {[gets $fh line] >= 0} {
      lassign [split $line " "] inst pinname rtl
      if {$rtl eq ""} { continue }
      incr mac_tot
      set cell [get_cells -quiet $inst]
      if {$cell eq "" || ![dict exists $act $rtl]} { continue }
      foreach pin [get_pins -of_objects $cell] {
        if {[get_property $pin lib_pin_name] eq $pinname} {
          lassign [dict get $act $rtl] a d
          sta::set_power_pin_activity $pin $a $d
          incr mac_hit; dict set used $rtl 1
        }
      }
    }
    close $fh
  }
  set net_hit 0
  foreach net [get_nets *] {
    set n [asp_norm [get_full_name $net]]
    if {[dict exists $used $n] || ![dict exists $act $n]} { continue }
    set drivers [asp_drive_pins $net]
    if {$drivers eq ""} { continue }
    lassign [dict get $act $n] a d
    foreach pin $drivers { sta::set_power_pin_activity $pin $a $d }
    incr net_hit; dict set used $n 1
  }
  asp_report activity_inputs_annotated $in_hit
  asp_report activity_inputs_total $in_tot
  asp_report activity_regs_annotated $reg_hit
  asp_report activity_regs_total $reg_tot
  asp_report activity_macro_pins_annotated $mac_hit
  asp_report activity_macro_pins_total $mac_tot
  asp_report activity_named_nets_annotated $net_hit
  asp_report activity_matched [dict size $used]
  asp_report activity_unmatched [expr {[dict size $act] - [dict size $used]}]
  set seeds [expr {$in_tot + $reg_tot + $mac_tot}]
  set hit [expr {$in_hit + $reg_hit + $mac_hit}]
  asp_report activity_coverage [expr {$seeds ? double($hit) / $seeds : 0.0}]
}

# Netlist names onto the netlist (gate-level simulation of this netlist): every net with a
# driver gets its own simulated activity on that driver.
proc asp_annotate_nets {file} {
  set act [asp_read $file]
  set clocks [asp_clock_ports]
  set tot 0; set hit 0; set miss 0
  foreach net [get_nets *] {
    set n [asp_norm [get_full_name $net]]
    set drivers [asp_drive_pins $net]
    set port ""
    foreach p [get_ports -quiet -of_objects $net] {
      if {[get_property $p direction] eq "input"} { set port $p }
    }
    if {$drivers eq "" && $port eq ""} { continue }
    if {[lsearch -exact $clocks $n] >= 0} { continue }
    incr tot
    if {![dict exists $act $n]} {
      incr miss
      if {$miss <= 40} { puts "ASP_UNMATCHED $n" }
      continue
    }
    lassign [dict get $act $n] a d
    foreach pin $drivers { sta::set_power_pin_activity $pin $a $d }
    if {$port ne ""} { sta::set_power_input_port_activity $port $a $d }
    incr hit
  }
  asp_report activity_nets_annotated $hit
  asp_report activity_nets_total $tot
  asp_report activity_matched $hit
  asp_report activity_unmatched [expr {[dict size $act] - $hit}]
  asp_report activity_coverage [expr {$tot ? double($hit) / $tot : 0.0}]
}
"""


def _clean(name: str) -> str:
    return name.replace("\\", "").replace(" ", "")


def activity_tcl(act: Activity, out: str | Path, *, source: str = "rtl",
                 macro_map: list[tuple[str, str, str]] | None = None) -> Path:
    """Write the annotation script (and its data file ``<out>.dat``); when sourced it
    prints ``ASP activity_*`` lines: matched names, the coverage and its parts.

    ``source="rtl"``: names from an RTL dump (ports, registers, ``macro_map`` entries
    ``(instance, pin, rtl name)``, other named nets). ``source="gate"``: names are the
    netlist's own nets, from a simulation of that netlist."""
    if source not in SOURCES:
        raise ValueError(f"activity source must be one of {SOURCES}")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = path.with_suffix(".dat")
    rows = []
    for name in sorted(act.toggles):
        if name == act.clock:
            continue  # the clock's activity comes from its definition
        rows.append(f"{act.rate(name):.6g} {min(1.0, act.duty(name)):.6g} {_clean(name)}\n")
    data.write_text("".join(rows))
    lines = [TCL_PROCS]
    if source == "rtl":
        mapfile = ""
        if macro_map:
            mp = path.with_suffix(".macros")
            mp.write_text("".join(f"{i} {p} {_clean(r)}\n" for i, p, r in macro_map))
            mapfile = str(mp)
        lines.append(f"asp_annotate_rtl {{{data}}} {{{mapfile}}}\n")
    else:
        lines.append(f"asp_annotate_nets {{{data}}}\n")
    lines.append(f'puts "ASP activity_cycles {act.cycles:g}"\n')
    path.write_text("".join(lines))
    return path


def macro_pin_map(rams: list[dict[str, Any]], dout: str = "dout_b") -> list[tuple[str, str, str]]:
    """``(macro instance, pin, RTL name)`` for every read-data bit of every RAM mapped onto
    FakeRAM macros by ``memory.wrapper_text``: the RTL RAM's ``rd_data[i]`` is the macro
    pin ``dout_b[i - lsb]`` of the slice holding bit ``i``."""
    from . import memory

    out = []
    for r in rams:
        shape = memory.RamShape(int(r["aw"]), int(r["dw"]))
        parts = memory.slices(shape)
        for k, (lsb, w) in enumerate(parts):
            inst = "u_macro" if len(parts) == 1 else f"u_macro_{k}"
            full = f"{r['path']}.g_{shape.macro}.{inst}"
            for b in range(w):
                out.append((full, f"{dout}[{b}]", f"{r['path']}.rd_data[{lsb + b}]"))
    return out


# ── port stimulus from a dump, for replaying it on a netlist ────────────────────────


def sample_ports(path: str | Path, scope: str, inputs: list[tuple[str, int]],
                 outputs: list[tuple[str, int]], *, clock: str = "clk"
                 ) -> list[tuple[str, str]]:
    """One ``(inputs_hex, outputs_hex)`` row per rising clock edge in a VCD: each port's
    value just before the edge (what the flip-flops sample, and what the outputs showed),
    ports concatenated in the order given, MSB first. Every port must be a signal directly
    under ``scope``."""
    path = Path(path)
    want = scope.split(".") if scope else []
    stack: list[str] = []
    ports = {n: w for n, w in [*inputs, *outputs]}
    ident: dict[str, str] = {}  # port name -> VCD id
    clk_id = None
    tok = _tokens(path)
    for t in tok:
        if t == "$scope":
            next(tok)
            stack.append(next(tok))
        elif t == "$upscope":
            if stack:
                stack.pop()
        elif t == "$var":
            _kind, _size, idc, ref = next(tok), next(tok), next(tok), next(tok)
            while next(tok) != "$end":
                pass
            ref = re.sub(r"\[[-\d:]+\]$", "", ref)
            if stack == want:
                if ref == clock and clk_id is None:
                    clk_id = idc
                if ref in ports and ref not in ident:
                    ident[ref] = idc
        elif t == "$enddefinitions":
            next(tok)
            break
    missing = [n for n in ports if n not in ident]
    if missing or clk_id is None:
        raise ValueError(f"{path}: scope {scope!r} lacks {missing or [clock]} (the netlist's "
                         "ports must be signals of the dumped unit)")
    watched = {ident[n]: n for n in ports}
    cur: dict[str, str] = {}
    before: dict[str, str] = {}  # value at the start of the current time step
    changed: set[str] = set()
    rows: list[tuple[str, str]] = []
    clk_val = "x"

    def bits(name: str, val: str) -> str:
        w = ports[name]
        if len(val) < w:
            val = (val[0] if val[0] in "xz" else "0") * (w - len(val)) + val
        return val[-w:]

    def row() -> tuple[str, str]:
        def cat(group: list[tuple[str, int]]) -> str:
            if not group:
                return "0"
            b = "".join(before.get(n, cur.get(n, "x" * w)) for n, w in group)
            return _hex(b)
        return cat(inputs), cat(outputs)

    def change(idc: str, val: str) -> None:
        nonlocal clk_val
        if idc == clk_id:
            if clk_val == "0" and val == "1":
                rows.append(row())
            clk_val = val
        if idc in watched:
            name = watched[idc]
            if name not in changed:
                before[name] = cur.get(name, "x" * ports[name])
                changed.add(name)
            cur[name] = bits(name, val)

    for t in tok:
        c = t[0]
        if c == "#":
            changed.clear()
            before.clear()
        elif c in "01xXzZ" and len(t) > 1:
            change(t[1:], c.lower())
        elif c in "bB":
            change(next(tok), t[1:].lower())
        elif c in "rR":
            next(tok)
    if not rows:
        raise ValueError(f"{path}: clock {clock!r} never rises under scope {scope!r}")
    return rows


def _hex(bits: str) -> str:
    """MSB-first bit string (x/z allowed) as hex digits, x where a nibble is unknown."""
    pad = (-len(bits)) % 4
    bits = "0" * pad + bits
    out = []
    for i in range(0, len(bits), 4):
        nib = bits[i:i + 4]
        out.append(format(int(nib, 2), "x") if set(nib) <= {"0", "1"} else "x")
    return "".join(out)


def stimulus_digest(rows: list[tuple[str, str]]) -> str:
    """A short hash of the input side of sampled rows: equal digests mean the unit saw the
    same input on every cycle."""
    h = hashlib.sha256()
    for ins, _ in rows:
        h.update(ins.encode() + b"\n")
    return h.hexdigest()[:12]


# Pitfall (measured, Verilator 5.050): unpacked arrays deeper than 32 entries (register
# files, histogram bins, flop-array memories) are left out of a trace by default, so their
# flip-flops cannot be annotated; every dump made here raises the limits.
TRACE_ARGS = ("--trace-max-array", "65536", "--trace-max-width", "65536")


def cocotb_dump(tb_dir: str | Path, *, saif: bool = False, timeout: int = 3600,
                make_args: list[str] | None = None) -> Path:
    """Run a cocotb + Verilator testbench with tracing on; return the dump it wrote.

    VCD by default (``VERILATOR_TRACE=1``); ``saif=True`` builds with Verilator's
    ``--trace-saif`` instead. Stale dumps are removed first so an old file never stands
    in for this run.
    """
    tb = Path(tb_dir).resolve()
    name = "dump.saif" if saif else "dump.vcd"
    for stale in ("dump.vcd", "dump.saif"):
        (tb / stale).unlink(missing_ok=True)
    # Pitfall: a sim_build compiled for one trace format is reused as is (a SAIF build
    # writes dump.saif even when VCD is wanted), so each format gets its own build.
    # VERILATOR_TRACE is deprecated in cocotb 2.x but still honoured (measured, 2.x).
    build = tb / ("sim_build_saif" if saif else "sim_build_vcd")
    stamp = build / "asp_trace_args.txt"  # a build is reused even when its arguments change
    want = " ".join(TRACE_ARGS)
    if build.is_dir() and (not stamp.is_file() or stamp.read_text() != want):
        shutil.rmtree(build)
    build.mkdir(parents=True, exist_ok=True)
    stamp.write_text(want)
    args = ["make", "-C", str(tb), "VERILATOR_TRACE=1", f"SIM_BUILD={build}",
            *(make_args or [])]
    env = {**subprocess_env(), "SIM": os.environ.get("SIM", "verilator")}
    # Pitfall: EXTRA_ARGS on the make command line replaces the testbench Makefile's
    # own `EXTRA_ARGS +=` (include dirs, -Wall); from the environment it is appended.
    env["EXTRA_ARGS"] = " ".join(a for a in (env.get("EXTRA_ARGS", ""), *TRACE_ARGS,
                                             "--trace-saif" if saif else "") if a)
    if shutil.which("make") is None:
        raise RuntimeError("make not found")
    proc = launch.make(args[1:], timeout=timeout, env=env)  # kills make's whole group
    dump = tb / name
    if proc.returncode != 0 or not dump.is_file():
        tail = "\n".join((proc.output or proc.why()).splitlines()[-20:])
        raise RuntimeError(f"no {name} from {tb} (exit {proc.returncode}):\n{tail}")
    return dump
