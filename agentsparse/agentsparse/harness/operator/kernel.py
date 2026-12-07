"""The operator kernel top: one generated, purely structural file wiring the shell
(``op_control``, ``op_in_port``, the resident port's ``mp_rd_adapter``, ``op_out_port``,
``mp_checksum``), the unit select and the operator units.

The same generated top is the cocotb toplevel in simulation and the Vitis RTL kernel on
the card, so both tiers run identical RTL. It is generated because the Vitis IP packager
needs literal port widths on the kernel top and because the unit list is a build choice:
``generate_top("op_krnl", ["op_passthrough", "op_dense_small"], p)``. Unit 0 is the
baseline slot (``op_passthrough``: the shell's own data movement with no compute).

Three AXI4 masters, one per region: ``m_axi_in`` (the feeder reads the stream operand),
``m_axi_res`` (the unit's resident reads), ``m_axi_out`` (the drain writes the output).
Each carries all five channels so the packager and the link see ordinary AXI4 masters;
the channels a port does not use are tied off here.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

from agentsparse.harness import lib, reset
from agentsparse.harness.memory_path import kernel as mp_kernel

from . import engines as _eng
from .model import config

RTL_DIR = Path(__file__).parent / "rtl"
VENDOR_UNPACKAGED = ("axi_intf.sv",)  # vendored files left out of every kernel (write_build)
UNITS_DIR = Path(__file__).parent / "units"
SHELL_MODULES = ("op_csr", "op_active", "op_counters", "op_control", "op_feed", "op_in_port",
                 "op_out_gate", "op_checksum",
                 "op_out_port", "op_unit_select")
SOFT_RESET_MODULES = ("op_soft_reset",)  # added by soft_reset=True only
MP_MODULES = ("mp_counters", "mp_rd_adapter", "mp_drain", "mp_checksum", "mp_passthrough")
BUILTIN_UNITS = ("op_passthrough", "op_dense_small")
UNIT_HELPERS = {"op_dense_small": ["op_ds_fetch", "op_ds_mac"]}
BASELINE = "op_passthrough"
NAME = "op_krnl"
PORTS = ("in", "res", "out")  # AXI masters m_axi_<port>

UNIT_PORTS = ("clk", "rst_n", "start", "done", "cfg_user", "cfg_frames", "cfg_opnd_base",
              "cfg_opnd_bytes", "in_valid", "in_ready", "in_data", "in_last", "req_valid",
              "req_ready", "req_addr", "req_beats", "req_tag", "rsp_valid", "rsp_ready",
              "rsp_data", "rsp_tag", "rsp_last", "out_valid", "out_ready", "out_data",
              "out_last")
SLICED = {"start": 1, "done": 1, "in_valid": 1, "in_ready": 1, "req_valid": 1,
          "req_ready": 1, "req_addr": "`MP_ADDR_W", "req_beats": "`MP_BEATS_W",
          "req_tag": "`MP_TAG_W", "rsp_valid": 1, "rsp_ready": 1, "out_valid": 1,
          "out_ready": 1, "out_data": "`MP_OUT_W", "out_last": 1}


FV_DIR = Path(__file__).parent / "fv"  # property files of the harness's own modules

# The slot's write port (README, *Write port*): what a unit that writes its resident memory
# declares, with the direction seen from the unit and the width the shell gives each net
# (a literal width is checked; a macro or parameter width is left to the elaborator).
# wr_dstrb (byte enables per beat) is optional: without it every byte of a beat is written.
WR_DIRS = {"wr_valid": "output", "wr_ready": "input", "wr_addr": "output",
           "wr_beats": "output", "wr_dvalid": "output", "wr_dready": "input",
           "wr_data": "output", "wr_dlast": "output", "wr_pending": "input",
           "wr_dstrb": "output"}
WR_OPTIONAL = ("wr_dstrb",)
WR_MODULE = "op_wr_adapter"
WR_SR_MODULE = "op_wr_sr_gate"  # with soft reset: between the unit's write port and the adapter
_DECL = re.compile(r"\b(input|output|inout)\b\s*(?:wire\b|logic\b|reg\b|var\s+logic\b)?\s*"
                   r"(?:signed\b)?\s*(\[[^\]]*\])?\s*([A-Za-z_]\w*)")


class WritePortError(ValueError):
    """A unit declares the slot's write port wrongly (a net missing, a direction or a
    literal width that is not the slot's)."""


def _wr_widths(p: dict[str, Any]) -> dict[str, int]:
    return {"wr_addr": p["ADDR_W"], "wr_beats": p["BEATS_W"], "wr_data": p["BEAT_W"],
            "wr_dstrb": p["BEAT_BYTES"], "wr_pending": p["WR_PEND_W"]}


def write_port(unit: str, sources: list[Path] | list[str],
               p: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The write port ``unit`` declares (``{"strb": bool}``), None when it has none (no
    port named ``wr_*``). Raises :class:`WritePortError` naming every net that is missing,
    unknown, in the wrong direction or of a wrong literal width, and what the port is."""
    header = reset.module_header(unit, sources)
    if header is None:
        return None
    decls = {m.group(3): (m.group(1), m.group(2)) for m in _DECL.finditer(header)}
    named = [n for n in decls if n.startswith("wr_")]
    if not named:
        return None
    p = p or config.params()
    widths = _wr_widths(p)
    why = [f"{n} missing" for n in WR_DIRS if n not in decls and n not in WR_OPTIONAL]
    why += [f"{n} is not a net of the write port" for n in named if n not in WR_DIRS]
    for n in named:
        if n not in WR_DIRS:
            continue
        d, rng = decls[n]
        if d != WR_DIRS[n]:
            why.append(f"{n} is an {d}, the port's is an {WR_DIRS[n]}")
        lit = re.fullmatch(r"\[\s*(\d+)\s*:\s*0\s*\]", rng or "[0:0]")
        want = widths.get(n, 1)
        if lit and int(lit.group(1)) + 1 != want:
            why.append(f"{n} is {int(lit.group(1)) + 1} bits, the slot gives {want}")
    if why:
        rows = ", ".join(f"{d} {n}" + (f" [{widths[n]}]" if n in widths else "")
                         + (" (optional)" if n in WR_OPTIONAL else "")
                         for n, d in WR_DIRS.items())
        raise WritePortError(f"{unit} declares the slot's write port wrongly: "
                             f"{'; '.join(why)}. The write port is (from the unit): {rows}; "
                             "wr_pending's width is `OP_WR_PEND_W (op_wr_params.svh) "
                             "(harness/operator/README.md, Write port)")
    return {"strb": "wr_dstrb" in decls}


def write_ports(units: list[str], sources: list[Path] | list[str],
                p: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """``{unit: write_port(...)}`` for the units among ``units`` that have one."""
    out = {}
    for u in units:
        wp = write_port(u, sources, p)
        if wp is not None:
            out[u] = wp
    return out


def sim_props(sources: list[Path | str], soft_reset: bool = False,
              engines: Any = None) -> list[Path]:
    """The property files (and the checkers they use) a simulation of a kernel binds as
    live assertions for the harness's own modules: those of ``harness/operator/fv/`` whose
    module is among ``sources`` (a unit such as ``op_rd_probe``) or in the kernel
    (``op_eng_sr_gate`` with soft reset and engines, ``op_wr_adapter`` with a unit that
    declares the write port, and ``op_wr_sr_gate`` when that kernel has soft reset).
    Empty when none applies."""
    from agentsparse.verify import prove

    names = {Path(s).stem for s in sources}
    if soft_reset and engines:
        names.add("op_eng_sr_gate")
    srcs = [Path(s) for s in sources]
    if any(re.search(r"\bwr_valid\b", reset.module_header(n, srcs) or "")
           for n in names):  # a unit with the write port: the kernel's write adapter
        names.add(WR_MODULE)
        if soft_reset:
            names.add(WR_SR_MODULE)
    props = [p for p in sorted(FV_DIR.glob("*_props.sv")) if p.name[:-9] in names]
    return [*prove.checkers(), *props] if props else []


def shell_sources(soft_reset: bool = False) -> list[Path]:
    """The shell's own and memory-path sources (library modules: :func:`with_library`)."""
    mp = mp_kernel.RTL_DIR
    extra = SOFT_RESET_MODULES if soft_reset else ()
    return [*(mp / f"{m}.sv" for m in MP_MODULES),
            *(RTL_DIR / f"{m}.sv" for m in (*SHELL_MODULES, *extra))]


def with_library(sources: list[Path]) -> list[Path]:
    """The library modules ``sources`` instantiate, first, then ``sources``. Only those:
    the packager drops a file outside the hierarchy and the .xo check then refuses it."""
    out = [*lib.used_by(sources), *sources]
    from agentsparse.results import pkgsrc  # records name the package files a run used

    pkgsrc.use(out)
    return out


def unit_sources(units: list[str], extra: list[str | Path] = ()) -> list[Path]:
    """Sources of the built-in units in ``units`` plus the caller's ``extra`` files."""
    out = [RTL_DIR / f"{h}.sv" for u in units for h in UNIT_HELPERS.get(u, [])]
    out += [RTL_DIR / f"{u}.sv" for u in units if u in BUILTIN_UNITS]
    for src in extra:
        path = Path(src).resolve()
        if path not in out:
            out.append(path)
    return out


def _axi_rows(port: str, p: dict[str, Any]) -> list[tuple[str, int, str]]:
    a, d, t, s = p["ADDR_W"], p["BEAT_W"], p["TAG_W"], p["BEAT_BYTES"]
    m = f"m_axi_{port}_"
    return [
        ("output", 1, m + "arvalid"), ("input ", 1, m + "arready"), ("output", a, m + "araddr"),
        ("output", 8, m + "arlen"), ("output", t, m + "arid"), ("output", 3, m + "arsize"),
        ("output", 2, m + "arburst"), ("input ", 1, m + "rvalid"), ("output", 1, m + "rready"),
        ("input ", d, m + "rdata"), ("input ", t, m + "rid"), ("input ", 1, m + "rlast"),
        ("output", 1, m + "awvalid"), ("input ", 1, m + "awready"), ("output", a, m + "awaddr"),
        ("output", 8, m + "awlen"), ("output", t, m + "awid"), ("output", 3, m + "awsize"),
        ("output", 2, m + "awburst"), ("output", 1, m + "wvalid"), ("input ", 1, m + "wready"),
        ("output", d, m + "wdata"), ("output", s, m + "wstrb"), ("output", 1, m + "wlast"),
        ("input ", 1, m + "bvalid"), ("output", 1, m + "bready"),
    ]


def _ports(p: dict[str, Any], extra: tuple[str, ...] = ()) -> str:
    rows = [
        ("input ", 1, "ap_clk"), ("input ", 1, "ap_rst_n"),
        ("input ", 1, "s_axi_control_awvalid"), ("output", 1, "s_axi_control_awready"),
        ("input ", 12, "s_axi_control_awaddr"), ("input ", 1, "s_axi_control_wvalid"),
        ("output", 1, "s_axi_control_wready"), ("input ", 32, "s_axi_control_wdata"),
        ("input ", 4, "s_axi_control_wstrb"), ("output", 1, "s_axi_control_bvalid"),
        ("input ", 1, "s_axi_control_bready"), ("output", 2, "s_axi_control_bresp"),
        ("input ", 1, "s_axi_control_arvalid"), ("output", 1, "s_axi_control_arready"),
        ("input ", 12, "s_axi_control_araddr"), ("output", 1, "s_axi_control_rvalid"),
        ("input ", 1, "s_axi_control_rready"), ("output", 32, "s_axi_control_rdata"),
        ("output", 2, "s_axi_control_rresp"),
    ]
    for port in (*PORTS, *extra):  # extra: an engine array's masters (engines.py)
        rows += _axi_rows(port, p)
    lines = []
    for i, (direction, width, name) in enumerate(rows):
        rng = f"[{width - 1}:0] " if width > 1 else ""
        sep = "," if i < len(rows) - 1 else ""
        lines.append(f"    {direction} logic {rng}{name}{sep}")
    return "\n".join(lines)


def _tie_offs(writer: str | None = None) -> str:
    lines = []
    for port in ("in", "res"):  # read-only ports: no writes
        m = f"m_axi_{port}_"
        if port == "res" and writer is not None:  # the unit's write port (op_wr_adapter)
            lines.append(f"  assign {m}awid = '0;")
            continue
        lines += [f"  assign {m}awvalid = 1'b0;", f"  assign {m}awaddr = '0;",
                  f"  assign {m}awlen = '0;", f"  assign {m}awid = '0;",
                  f"  assign {m}awsize = '0;", f"  assign {m}awburst = '0;",
                  f"  assign {m}wvalid = 1'b0;", f"  assign {m}wdata = '0;",
                  f"  assign {m}wstrb = '0;", f"  assign {m}wlast = 1'b0;",
                  f"  assign {m}bready = 1'b1;"]
    m = "m_axi_out_"  # write-only port: no reads
    lines += [f"  assign {m}arvalid = 1'b0;", f"  assign {m}araddr = '0;",
              f"  assign {m}arlen = '0;", f"  assign {m}arid = '0;", f"  assign {m}arsize = '0;",
              f"  assign {m}arburst = '0;", f"  assign {m}rready = 1'b1;",
              f"  assign {m}awid = '0;"]
    return "\n".join(lines)


def _unit_instance(k: int, unit: str, soft_reset: bool = False, rst_ni: bool = False,
                   wr: dict[str, Any] | None = None) -> str:
    conns = []
    for port in UNIT_PORTS:
        if port == "rst_n" and soft_reset:
            sig = "unit_rst_n"  # held in reset by op_soft_reset
        elif port in SLICED:
            w = SLICED[port]
            sig = f"u_{port}[{k}]" if w == 1 else f"u_{port}[{w}*{k}+:{w}]"
        else:
            sig = port
        conns.append(f"      .{port}({sig})")
        if port == "rst_n" and rst_ni:  # harness/reset.py: only to a unit that has the port
            conns.append(f"      .{reset.PORT}({'unit_rst_ni' if soft_reset else 'rst_ni'})")
        if port == "rsp_last" and wr is not None:  # the slot's write port (op_wr_adapter)
            conns += [f"      .{n}" for n in WR_DIRS if n not in WR_OPTIONAL or wr["strb"]]
    return f"  {unit} u_unit{k} (\n" + ",\n".join(conns) + "\n  );\n"


def _write_block(wr: dict[str, Any], soft_reset: bool = False) -> str:
    """The plain kernel's write port: one unit's ``wr_*`` nets through ``op_wr_adapter``
    onto the write channels of ``m_axi_res`` (the resident master: the unit writes the
    memory it reads). ``soft_reset``: through ``op_wr_sr_gate`` first (the unit sits in
    op_soft_reset's unit reset; its bursts are completed and acknowledged, ``wr_quiet``,
    before the call ends)."""
    g = "g_" if soft_reset else ""  # the adapter side of the gate
    gated = ("wr_valid", "wr_ready", "wr_addr", "wr_beats", "wr_dvalid", "wr_dready",
             "wr_data", "wr_dstrb", "wr_dlast")
    conns = ["      .clk", "      .rst_n",
             *(f"      .{n}({g}{n})" if g and n in gated else f"      .{n}" for n in WR_DIRS)]
    conns += [f"      .m_{c}(m_axi_res_{c})" for c in (
        "awvalid", "awready", "awaddr", "awlen", "awsize", "awburst", "wvalid", "wready",
        "wdata", "wstrb", "wlast", "bvalid", "bready")]
    strb = "" if wr["strb"] else "  assign wr_dstrb = '1;  // the unit writes whole beats\n"
    gate = ""
    if soft_reset:
        gc = ["      .clk", "      .rst_n", "      .hold(!unit_rst_n)"]
        gc += [f"      .u_{n}({n})" for n in gated] + [f"      .{n}(g_{n})" for n in gated]
        gc += ["      .wr_pending", "      .quiet(wr_quiet)"]
        gate = ("  logic g_wr_valid, g_wr_ready, g_wr_dvalid, g_wr_dready, g_wr_dlast;\n"
                "  logic [`MP_ADDR_W-1:0] g_wr_addr;\n"
                "  logic [`MP_BEATS_W-1:0] g_wr_beats;\n"
                "  logic [`MP_BEAT_W-1:0] g_wr_data;\n"
                "  logic [`MP_BEAT_BYTES-1:0] g_wr_dstrb;\n\n"
                f"  {WR_SR_MODULE} u_res_wr_gate (  // the write port legal in a soft reset\n"
                + ",\n".join(gc) + "\n  );\n\n")
    return ("  // the unit's write port onto m_axi_res (op_wr_adapter): it writes resident memory\n"
            "  logic wr_valid, wr_ready, wr_dvalid, wr_dready, wr_dlast;\n"
            "  logic [`MP_ADDR_W-1:0] wr_addr;\n"
            "  logic [`MP_BEATS_W-1:0] wr_beats;\n"
            "  logic [`MP_BEAT_W-1:0] wr_data;\n"
            "  logic [`MP_BEAT_BYTES-1:0] wr_dstrb;\n"
            "  logic [`OP_WR_PEND_W-1:0] wr_pending;\n"
            "  assign wr_idle = (wr_pending == '0);  // every burst acknowledged\n"
            f"{strb}\n{gate}"
            f"  {WR_MODULE} u_res_wr (\n" + ",\n".join(conns) + "\n  );\n\n")


def _axi_conns(port: str, prefix: str, chans: tuple[str, ...]) -> list[str]:
    names = {"ar": ("arvalid", "arready", "araddr", "arlen", "arid", "arsize", "arburst"),
             "r": ("rvalid", "rready", "rdata", "rid", "rlast"),
             "aw": ("awvalid", "awready", "awaddr", "awlen", "awsize", "awburst"),
             "w": ("wvalid", "wready", "wdata", "wstrb", "wlast"), "b": ("bvalid", "bready")}
    return [f"      .{prefix}{n}(m_axi_{port}_{n})" for c in chans for n in names[c]]


def _lite(s: str, engines: Any) -> str:
    """op_control's AXI-Lite net: with an engine array its read word is ORed with the
    array's register bank (op_eng_regs) before it leaves the kernel."""
    return "csr_rdata" if engines is not None and s == "rdata" else f"s_axi_control_{s}"


def _eng_unused(engines: Any) -> str:
    if engines is None:
        return ""
    return "".join(f", {x}" for x in _eng.unused_inputs(engines))


# op_soft_reset sits between the unit select and the shell: the select's nets of these
# signals are renamed sel_<name> and the shell keeps the plain names
SR_GATED = ("start", "done", "in_valid", "in_ready", "req_valid", "req_ready", "req_addr",
            "req_beats", "req_tag", "rsp_valid", "rsp_ready", "out_valid", "out_ready",
            "out_data", "out_last")


def _soft_reset_block(engines: Any = None, writer: bool = False, wr_idle: bool = False
                      ) -> str:
    lite = ("awvalid", "awready", "awaddr", "wvalid", "wready", "wdata", "bvalid", "bready")
    conns = ["      .clk", "      .rst_n"]
    conns += [f"      .s_{c}(s_axi_control_{c})" for c in lite]
    conns += ["      .start", "      .frames(cfg_frames)", "      .u_done(sel_done)",
              "      .done",
              # a writer: the slot is busy until its writes are acknowledged (wr_idle)
              "      .drain_idle(drain_idle && wr_idle)" if wr_idle else "      .drain_idle",
              "      .drain_idle_sr(drain_idle_ctl)",
              # an engine array: the call also ends only once every engine's port is quiet
              # a writer: once its bursts are complete and acknowledged (op_wr_sr_gate)
              "      .feed_idle(feed_idle && eng_quiet)" if engines is not None else
              "      .feed_idle(feed_idle && wr_quiet)" if writer else "      .feed_idle",
              "      .res_occ", "      .res_arvalid(m_axi_res_arvalid)",
              "      .u_start(sel_start)", "      .unit_rst_n",
              "      .unit_rst_ni"]
    for s in ("in_valid", "in_ready", "req_valid", "req_ready", "req_addr", "req_beats",
              "req_tag", "rsp_valid", "rsp_ready", "out_valid", "out_ready", "out_data",
              "out_last"):
        conns += [f"      .{s}", f"      .u_{s}(sel_{s})"]
    return ("  // soft reset (model/csr.py SOFT_RESET): between the unit select and the shell\n"
            "  logic unit_rst_n, drain_idle_ctl, sel_start, sel_done, sel_in_valid, sel_in_ready;\n"
            + "  logic unit_rst_ni;  // unit_rst_n as a register: the units' vendored cells\n"
            +
            "  logic sel_req_valid, sel_req_ready, sel_rsp_valid, sel_rsp_ready, sel_out_valid;\n"
            "  logic sel_out_ready, sel_out_last;\n"
            "  logic [`MP_ADDR_W-1:0] sel_req_addr;  // a request op_soft_reset may keep\n"
            "  logic [`MP_BEATS_W-1:0] sel_req_beats;\n"
            "  logic [`MP_TAG_W-1:0] sel_req_tag;\n"
            "  logic [`MP_OUT_W-1:0] sel_out_data;\n"
            + ("  logic wr_quiet;  // the write port quiet (op_wr_sr_gate)\n" if writer else "")
            + "\n"
            "  op_soft_reset u_soft_reset (\n" + ",\n".join(conns) + "\n  );\n\n")


def generate_top(name: str, units: list[str], p: dict[str, Any], soft_reset: bool = False,
                 rst_ni_units: Collection[str] | None = None, engines: Any = None,
                 writer: tuple[str, dict[str, Any]] | None = None) -> str:
    """The kernel top ``name`` with ``units`` behind the unit select (unit k = UNIT_SEL k).
    ``soft_reset`` adds ``op_soft_reset`` between the select and the shell (a new
    register, SOFT_RESET). ``rst_ni_units``: the units with an ``rst_ni`` port
    (``harness/reset.py``), driven by ``op_control``'s registered reset (with soft reset,
    by ``op_soft_reset``'s, which follows the unit's gated reset); None: those among the
    built-in units. ``engines``: an :class:`engines.EngineSpec` (opt-in): its unit's
    slot holds the generated engine array, with a master per engine; None: the plain
    kernel, unchanged. ``writer``: ``(unit, write_port(...))`` of the one unit outside an
    engine array that declares the slot's write port; its ``wr_*`` nets reach
    ``op_wr_adapter`` on ``m_axi_res``'s write channels, with ``soft_reset`` through
    ``op_wr_sr_gate`` (None: the plain kernel as before, byte for byte)."""
    if writer is not None and engines is not None:
        raise ValueError(f"{writer[0]} writes through m_axi_res and the kernel has an engine "
                         "array: one or the other (the engine unit writes through its own "
                         "master)")
    if not 1 <= len(units) <= 15:
        raise ValueError("a kernel holds 1..15 units (GEOMETRY [23:20])")
    if "op_dense_small" in units:
        config.check_dense_small(p)
    if rst_ni_units is None:
        rst_ni_units = reset.units_taking_rst_ni(units, unit_sources(units))
    n = len(units)
    unit_list = ", ".join(f"{k} {u}" for k, u in enumerate(units))
    vec = "\n".join(
        f"  logic [{'N_UNITS' if w == 1 else f'N_UNITS*{w}'}-1:0] u_{port};"
        for port, w in SLICED.items())
    checks = " || ".join([
        f"`MP_ADDR_W != {p['ADDR_W']}", f"`MP_BEAT_W != {p['BEAT_W']}",
        f"`MP_TAG_W != {p['TAG_W']}", f"`MP_BEAT_BYTES != {p['BEAT_BYTES']}",
        f"`MP_OUT_W != {p['OUT_W']}", f"`OP_N_OPND != {p['N_OPND']}"])
    in_port = ",\n".join(
        ["      .clk", "      .rst_n", "      .start",
         "      .base(cfg_opnd_base[`MP_ADDR_W-1:0])",
         "      .nbytes(cfg_opnd_bytes[`OP_OPND_BYTES_W-1:0])", "      .frame_bytes",
         *(f"      .{n}" for n in ("in_valid", "in_ready", "in_data", "in_last"))]
        + _axi_conns("in", "m_", ("ar", "r"))
        + ["      .ev(feed_ev)", "      .beats(feed_beats)", "      .occupancy(feed_occ)",
           "      .idle(feed_idle)"])
    res_port = ",\n".join(
        ["      .clk", "      .rst_n"]
        + [f"      .{n}" for n in ("req_valid", "req_ready", "req_addr", "req_beats",
                                  "req_tag", "rsp_valid", "rsp_ready", "rsp_data", "rsp_tag",
                                  "rsp_last")]
        + _axi_conns("res", "m_", ("ar", "r")) + ["      .occupancy(res_occ)"])
    out_port = ",\n".join(
        ["      .clk", "      .rst_n", "      .start", "      .frames(cfg_frames)",
         "      .out_base", "      .out_bytes", "      .u_valid(out_valid)",
         "      .u_ready(out_ready)", "      .u_data(out_data)", "      .u_last(out_last)"]
        + _axi_conns("out", "m_", ("aw", "w", "b")) + ["      .idle(drain_idle)"])
    sel = ",\n".join(
        ["      .sel(unit_sel)"]
        + [(f"      .{s}(sel_{s})" if soft_reset and s in SR_GATED else f"      .{s}")
           for s in ("start", "done", "in_valid", "in_ready", "req_valid",
                     "req_ready", "req_addr", "req_beats", "req_tag",
                     "rsp_valid", "rsp_ready", "out_valid", "out_ready",
                     "out_data", "out_last")]
        + [f"      .u_{port}" for port in SLICED])
    # a unit that writes (a writer, or engines with a write port): STATUS stays busy until
    # every write burst is acknowledged, so the host (or the next call) never reads memory
    # a call is still writing, whatever the unit's done says
    wr_any = writer is not None or bool(engines is not None and engines.wr)
    sr_block = _soft_reset_block(engines, writer is not None, wr_any) if soft_reset else ""
    wr_decl = ("  logic wr_idle;  // every write burst acknowledged (STATUS busy until then)\n"
               if wr_any else "")
    ctl_idle = ("drain_idle(drain_idle_ctl)" if soft_reset else
                "drain_idle(drain_idle && wr_idle)" if wr_any else "drain_idle")
    instances = "".join(
        _eng.array_instance(k, name, engines, SLICED, UNIT_PORTS, soft_reset)
        if engines is not None and k == engines.slot
        else _unit_instance(k, u, soft_reset, u in rst_ni_units,
                            writer[1] if writer is not None and writer[0] == u else None)
        for k, u in enumerate(units))
    if writer is not None:
        instances = _write_block(writer[1], soft_reset) + instances
    if engines is not None:
        instances += "\n" + _eng.top_block(name, engines, SLICED, soft_reset)
    sink = "unit_rst_ni, rst_ni" if soft_reset else "rst_ni"  # no unit may take it
    res_w = ("" if writer is not None else
             "\n                    m_axi_res_bvalid, m_axi_res_awready, m_axi_res_wready,")
    wr_inc = '\n`include "op_wr_params.svh"' if writer is not None else ""
    eng_ties = "" if engines is None else chr(10) + _eng.tie_offs(engines)
    wr_doc = (f"\n//             {writer[0]} writes resident memory through op_wr_adapter on "
              "m_axi_res" if writer is not None else "")
    return f"""// GENERATED by agentsparse.harness.operator.kernel; never edit by hand.
// Module:     {name}
// Function:   Operator kernel top: the shell (op_control, op_in_port, the resident
//             port's mp_rd_adapter, op_out_port, mp_checksum) and the units
//             {unit_list} behind the unit select (UNIT_SEL register).{wr_doc}
// Golden:     none (structural)
// Latency:    as op_control, op_in_port, mp_rd_adapter and op_out_port
// Interfaces: ap_clk, ap_rst_n; AXI-Lite slave s_axi_control (user-managed registers,
//             model/csr.py); AXI4 masters m_axi_in (stream operand reads), m_axi_res
//             (resident reads), m_axi_out (output writes)
// Parameters: literal port widths from model/config.py, checked against the headers
`include "mp_params.svh"
`include "op_params.svh"{wr_inc}

module {name} (
{_ports(p, () if engines is None else tuple(engines.masters))}
);

  localparam int unsigned N_UNITS = {n};  // units behind the select

  if ({checks}) begin : gen_check_widths
    $error("{name}: literal port widths out of sync with the generated headers");
  end

  logic clk, rst_n, start, run, done, drain_idle, csum_idle, feed_idle;
  logic [`MP_SEL_W-1:0] unit_sel;
  logic [`OP_FRAMES_W-1:0] cfg_frames;
  logic [`OP_OPND_BYTES_W-1:0] frame_bytes, out_bytes;
  logic [`MP_CFG_W-1:0] cfg_user;
  logic [`MP_ADDR_W-1:0] out_base, req_addr;
  logic [`OP_N_OPND*`MP_ADDR_W-1:0] cfg_opnd_base;
  logic [`OP_N_OPND*`OP_OPND_BYTES_W-1:0] cfg_opnd_bytes;
  logic in_valid, in_ready, in_last, req_valid, req_ready, rsp_valid, rsp_ready, rsp_last;
  logic out_valid, out_ready, out_last;
  logic [`MP_BEAT_W-1:0] in_data, rsp_data;
  logic [`MP_OUT_W-1:0] out_data;
  logic [`MP_BEATS_W-1:0] req_beats, feed_beats;
  logic [`MP_TAG_W-1:0] req_tag, rsp_tag;
  logic [`OP_FEED_EV_W-1:0] feed_ev;
  logic [`MP_OCC_W-1:0] feed_occ, res_occ;
  logic [`MP_CSUM_W-1:0] checksum;
  logic rst_ni;  // op_control's copy of rst_n: the units' vendored cells (harness/reset.py)
{wr_decl}{vec}

  assign clk = ap_clk;
{_tie_offs(writer[0] if writer is not None else None)}{eng_ties}

  op_control #(
      .N_UNITS(N_UNITS)
  ) u_control (
      .clk,
      .ap_rst_n,
      .rst_n,
      .rst_ni,
{",".join(chr(10) + f"      .s_{s}({_lite(s, engines)})" for s in (
        "awvalid", "awready", "awaddr", "wvalid", "wready", "wdata", "wstrb", "bvalid",
        "bready", "bresp", "arvalid", "arready", "araddr", "rvalid", "rready", "rdata",
        "rresp"))[1:]},
      .start,
      .run,
      .unit_sel,
      .frames(cfg_frames),
      .frame_bytes,
      .cfg_user,
      .out_base,
      .out_bytes,
      .opnd_base(cfg_opnd_base),
      .opnd_bytes(cfg_opnd_bytes),
      .done,
      .{ctl_idle},
      .csum_idle,
      .feed_idle,
      .res_ev({{req_valid && req_ready, rsp_valid && rsp_ready, req_valid && !req_ready,
               rsp_valid && !rsp_ready, out_valid && out_ready, out_valid && !out_ready}}),
      .res_beats(req_beats),
      .res_occ,
      .res_arvalid(m_axi_res_arvalid),
      .res_rvalid(m_axi_res_rvalid),
      .in_ev({{feed_ev, in_valid && in_ready, in_valid && !in_ready}}),
      .in_beats(feed_beats),
      .in_occ(feed_occ),
      .checksum
  );

  op_in_port u_in_port (
{in_port}
  );

  mp_rd_adapter u_res_port (
{res_port}
  );

  op_out_port u_out_port (
{out_port}
  );

  op_checksum u_checksum (
      .clk,
      .rst_n,
      .clear     (start),
      .beat_valid(out_valid && out_ready),
      .beat_data (out_data),
      .checksum,
      .idle      (csum_idle)
  );

  op_unit_select #(
      .N_UNITS(N_UNITS)
  ) u_select (
{sel}
  );

{sr_block}{instances}
  logic unused;
  assign unused = &{{1'b0, run, {sink}, m_axi_in_bvalid, m_axi_in_awready, m_axi_in_wready,{res_w}
                    m_axi_out_arready, m_axi_out_rvalid, m_axi_out_rdata, m_axi_out_rid,
                    m_axi_out_rlast{_eng_unused(engines)}}};

endmodule : {name}
"""


def write_build(build_dir: str | Path, units: list[str], overrides: dict[str, Any] | None = None,
                name: str = NAME, extra_sources: list[str | Path] = (),
                soft_reset: bool = False, engines: dict[str, Any] | None = None,
                sequencer: bool = False) -> dict[str, Any]:
    """Write ``gen/op_params.svh``, ``gen/mp_params.svh`` and ``gen/<name>.sv`` into
    ``build_dir``; returns the effective parameters, the include directory, the top file
    and the full source list (library, memory-path, shell, units, top). ``engines``
    (``{unit: n}`` or ``{unit: {"n", "pcs"}}``, opt-in) replicates that unit as an engine
    array (``engines.py``: ``gen/<name>_eng.sv`` and the engine modules join the
    sources; the result's ``engines`` is its :class:`engines.EngineSpec`)."""
    if not units or units[0] != BASELINE:
        raise ValueError(f"unit 0 must be the baseline {BASELINE}")
    p = config.params(overrides)
    gen = Path(build_dir) / "gen"
    config.emit(gen, overrides)
    top = gen / f"{name}.sv"
    usrc = unit_sources(units, list(extra_sources))
    rst_ni_units = reset.units_taking_rst_ni(units, usrc)
    wports = write_ports(units, usrc, p)  # refuses a write port declared wrongly
    spec = None
    if engines:
        spec = _eng.spec_for(units, engines, rst_ni_units, list(wports),
                             strb_units=[u for u, w in wports.items() if w["strb"]])
    plain = [u for u in wports if spec is None or u != spec.unit]
    if len(plain) > 1:
        raise WritePortError(f"units {plain} declare a write port; a kernel connects one "
                             "unit's (on m_axi_res), or an engine array's")
    writer = (plain[0], wports[plain[0]]) if plain else None
    text = generate_top(name, units, p, soft_reset, rst_ni_units, engines=spec, writer=writer)
    if sequencer:  # opt-in: the call sequencer on the register bus (seq_build.py)
        from . import seq_build as sq

        text = sq.add_to_top(text, p, len(units), spec)
    top.write_text(text)
    eng_src: list[Path] = []
    if spec is not None:
        arr = gen / f"{_eng.array_name(name)}.sv"
        arr.write_text(_eng.generate_array(name, spec))
        mods = (*spec.modules, *(_eng.WR_MODULES if spec.wr else ()),
                *(_eng.SR_MODULES if soft_reset else ()),
                *(_eng.WR_SR_MODULES if soft_reset and spec.wr else ()))
        eng_src = [*(RTL_DIR / f"{m}.sv" for m in mods), RTL_DIR / "op_active.sv", arr]
    shell = shell_sources(soft_reset)
    if writer is not None:
        eng_src.insert(0, RTL_DIR / f"{WR_MODULE}.sv")
        if soft_reset:
            eng_src.insert(0, RTL_DIR / f"{WR_SR_MODULE}.sv")
    seq_src = [RTL_DIR / f"{m}.sv" for m in sq.MODULES] if sequencer else []
    sources = with_library([*shell, *usrc, *(s for s in eng_src if s not in shell), *seq_src,
                            top])
    # the vendored axi interfaces serve only the cells' *_intf wrappers, which no kernel
    # instantiates; Vivado's IP packager rejects their struct ports (IP_Flow 19-4824)
    sources = [s for s in sources if Path(s).name not in VENDOR_UNPACKAGED]
    out = {"params": p, "include_dir": gen, "top_file": top, "sources": sources,
           "units": list(units), "name": name, "soft_reset": soft_reset}
    if spec is not None:
        out["engines"] = spec
    if writer is not None:
        out["writer"] = writer[0]
    if sequencer:
        out["sequencer"] = sq.spec(len(units), spec)
    return out
