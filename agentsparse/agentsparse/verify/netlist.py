"""Synthesized netlists for gate-level simulation, and the port list they expose.

Two producers:

- **Vivado** (preferred, it is the tool the FPGA numbers come from): ``synth_design
  -mode out_of_context`` then ``write_verilog -mode funcsim``. The netlist instantiates
  UNISIM primitives and is simulated with Vivado's ``xsim`` against ``unisims_ver``.
  Verilator cannot run it: the vendor primitive models compare inputs against ``1'bz``
  (Verilator: "Unsupported: tristate in top-level IO") and use procedural
  ``assign``/``deassign`` for the global set/reset; this was measured on Verilator 5.050
  with the 2023.2 models and is why ``xsim`` is the simulator for this netlist.
- **yosys** (when Vivado is absent): ``synth -flatten`` to yosys's generic gate library,
  written as plain Verilog (assigns and ``always @(posedge)`` flops, memories mapped to
  flops), which Verilator simulates directly. It checks the RTL-to-gates semantics of the
  open frontend, not Vivado's.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import load_site, tool_path
from agentsparse.hwtools.slots import vendor_slot

DATA = Path(__file__).parent / "data"
TCL = DATA / "gls_netlist.tcl"
LOG_TAIL = 40


@dataclass(frozen=True)
class Port:
    name: str
    direction: str  # input, output, inout
    width: int


_PORT = re.compile(r"^\s*(input|output|inout)\s+(?:wire\s+|reg\s+|logic\s+)?(?:signed\s+)?"
                   r"(?:\[\s*(-?\d+)\s*:\s*(-?\d+)\s*\]\s*)?([A-Za-z_][A-Za-z0-9_$]*)\s*;",
                   re.M)


def module_text(text: str, top: str) -> str:
    m = re.search(rf"^\s*module\s+{re.escape(top)}\b", text, re.M)
    if not m:
        raise ValueError(f"netlist has no module {top}")
    end = text.find("endmodule", m.end())
    return text[m.start(): end]


def ports(text: str, top: str) -> list[Port]:
    """Ports of ``top`` in declaration order, from a non-ANSI netlist header (both
    Vivado's ``input [7:0]in_data;`` and yosys's ``input [7:0] in_data;``)."""
    out = []
    for m in _PORT.finditer(module_text(text, top)):
        msb, lsb = m.group(2), m.group(3)
        width = abs(int(msb) - int(lsb)) + 1 if msb is not None else 1
        out.append(Port(m.group(4), m.group(1), width))
    if not out:
        raise ValueError(f"no port declarations found in module {top}")
    return out


def primitive_counts(text: str) -> dict[str, int]:
    """UNISIM instances in a Vivado netlist, by primitive name."""
    counts: dict[str, int] = {}
    for m in re.finditer(r"^\s{2}([A-Z][A-Z0-9_]+)\s*(?:#\(|\\|[a-z_])", text, re.M):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    return dict(sorted(counts.items()))


def vivado_netlist(srcs: list[Path], top: str, incdirs: list[Path], workdir: Path, *,
                   part: str | None = None, timeout: int = 3600) -> dict[str, Any]:
    vivado = tool_path("vivado")
    if vivado is None:
        return {"ok": False, "skipped": True, "error": "vivado not found"}
    part = part or load_site().get("part")
    if not part:
        return {"ok": False, "error": "no FPGA part (site config 'part' or [target] part)"}
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    incs = ",".join(str(Path(d).resolve()) for d in incdirs) or "-"
    tclargs = [str(workdir), top, part, incs, *(str(Path(s).resolve()) for s in srcs)]
    with vendor_slot("vivado"):  # host-wide limit on concurrent vendor jobs
        started = time.monotonic()
        proc = launch.vivado(TCL, tclargs, log=workdir / "vivado.log", exe=vivado,
                             cwd=workdir, timeout=timeout)
    if proc.timed_out:
        return {"ok": False, "error": f"vivado timed out after {timeout}s"}
    log = proc.output if proc.ran else proc.why()
    netlist = workdir / f"{top}_netlist.v"
    out: dict[str, Any] = {"tool": "vivado", "part": part, "netlist": str(netlist),
                           "seconds": round(time.monotonic() - started, 1),
                           "version": _vivado_version(log)}
    if "ASP_GLS_NETLIST_DONE" not in log or not netlist.is_file():
        errors = [ln for ln in log.splitlines() if ln.startswith("ERROR")][:10]
        out.update(ok=False, error="; ".join(errors) or "synthesis did not finish",
                   log_tail="\n".join(log.splitlines()[-LOG_TAIL:]))
        return out
    out["ok"] = True
    out["primitives"] = primitive_counts(netlist.read_text())
    return out


def yosys_netlist(srcs: list[Path], top: str, incdirs: list[Path], workdir: Path, *,
                  timeout: int = 1800) -> dict[str, Any]:
    yosys = tool_path("yosys")
    if yosys is None:
        return {"ok": False, "skipped": True, "error": "yosys not found"}
    workdir.mkdir(parents=True, exist_ok=True)
    netlist = workdir / f"{top}_netlist.v"
    from agentsparse.hwtools.synth import yosys_reads

    # slang when a vendored cell is among the sources (yosys' parser rejects them)
    reads = yosys_reads([Path(s).resolve() for s in srcs], top,
                        [Path(d).resolve() for d in incdirs])
    script = (f"{reads}; hierarchy -check -top {top}; synth -flatten -top {top}; "
              f"opt_clean -purge; write_verilog -noattr {netlist}")
    started = time.monotonic()
    proc = launch.yosys(["-q", "-p", script], exe=yosys, timeout=timeout)
    log = proc.output if proc.ran else proc.why()
    (workdir / "yosys.log").write_text(log)
    out: dict[str, Any] = {"tool": "yosys", "netlist": str(netlist),
                           "seconds": round(time.monotonic() - started, 1),
                           "version": _yosys_version(yosys)}
    if proc.returncode != 0 or not netlist.is_file():
        out.update(ok=False, error="yosys synthesis failed",
                   log_tail="\n".join(log.splitlines()[-LOG_TAIL:]))
        return out
    out["ok"] = True
    return out


def _vivado_version(log: str) -> str | None:
    m = re.search(r"Vivado v(\S+)", log)
    return m.group(1) if m else None


def _yosys_version(yosys: str) -> str | None:
    proc = launch.yosys(["-V"], exe=yosys, timeout=30)
    return proc.stdout.strip().split(" (")[0] or None
