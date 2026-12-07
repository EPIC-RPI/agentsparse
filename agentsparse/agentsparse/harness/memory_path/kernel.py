"""The kernel top: one generated, purely structural file that wires the wrapper
(``mp_control``, ``mp_datapath``), the unit select and the units together.

The same generated top is the cocotb toplevel in simulation and the Vitis RTL kernel on the
card, so the two tiers run identical RTL. It is generated (not hand-written) because the
Vitis IP packager needs literal port widths on the kernel top and because the unit list is
a build choice: ``generate_top("mp_krnl", ["mp_passthrough", "mp_index_gather"], p)``.
Unit 0 should be the baseline, so ``UNIT_SEL = 0`` always runs it.

**Reset.** ``ap_rst_n`` must come with the reset of the AXI interconnect the kernel's
master is on (as a Vitis kernel reset does). The wrapper synchronizes it in two stages
(``mp_control``), so for two cycles after ``ap_rst_n`` falls the AXI master is not yet held
inactive: a small compliance gap at reset entry, harmless when the interconnect is reset
too. The simulations reset their memory model with the kernel's synchronized reset and do
not model a kernel reset under a live interconnect.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

from agentsparse.harness import lib, reset

from .model import config

RTL_DIR = Path(__file__).parent / "rtl"
HARNESS_MODULES = ("mp_control", "mp_csr", "mp_counters", "mp_datapath", "mp_rd_adapter",
                   "mp_consumer", "mp_drain", "mp_checksum", "mp_unit_select")
BUILTIN_UNITS = ("mp_passthrough", "mp_index_gather", "mp_zip2", "mp_dup")
UNIT_HELPERS = {"mp_index_gather": ["mp_index_prefetch"],  # sources a built-in unit needs
                "mp_zip2": ["mp_zip_issue"]}
BASELINE = "mp_passthrough"


def harness_sources() -> list[Path]:
    """Every harness source a kernel needs, library modules first, and the vendored cells
    the shell uses (``sync`` in ``mp_control``)."""
    own = [*lib.SOURCES.values(), *(RTL_DIR / f"{m}.sv" for m in HARNESS_MODULES)]
    return lib.with_library(own)


def unit_sources(units: list[str], extra: list[str | Path] = ()) -> list[Path]:
    """Sources of the built-in units in ``units`` plus the caller's ``extra`` files."""
    out = [RTL_DIR / f"{h}.sv" for u in units for h in UNIT_HELPERS.get(u, [])]
    out += [RTL_DIR / f"{u}.sv" for u in units if u in BUILTIN_UNITS]
    for src in extra:
        path = Path(src).resolve()
        if path not in out:
            out.append(path)
    return out


def _ports(p: dict[str, Any]) -> str:
    a, d, t, s = p["ADDR_W"], p["BEAT_W"], p["TAG_W"], p["BEAT_BYTES"]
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
        ("output", 1, "m_axi_gmem_arvalid"), ("input ", 1, "m_axi_gmem_arready"),
        ("output", a, "m_axi_gmem_araddr"), ("output", 8, "m_axi_gmem_arlen"),
        ("output", t, "m_axi_gmem_arid"), ("output", 3, "m_axi_gmem_arsize"),
        ("output", 2, "m_axi_gmem_arburst"), ("input ", 1, "m_axi_gmem_rvalid"),
        ("output", 1, "m_axi_gmem_rready"), ("input ", d, "m_axi_gmem_rdata"),
        ("input ", t, "m_axi_gmem_rid"), ("input ", 1, "m_axi_gmem_rlast"),
        ("output", 1, "m_axi_gmem_awvalid"), ("input ", 1, "m_axi_gmem_awready"),
        ("output", a, "m_axi_gmem_awaddr"), ("output", 8, "m_axi_gmem_awlen"),
        ("output", t, "m_axi_gmem_awid"), ("output", 3, "m_axi_gmem_awsize"),
        ("output", 2, "m_axi_gmem_awburst"), ("output", 1, "m_axi_gmem_wvalid"),
        ("input ", 1, "m_axi_gmem_wready"), ("output", d, "m_axi_gmem_wdata"),
        ("output", s, "m_axi_gmem_wstrb"), ("output", 1, "m_axi_gmem_wlast"),
        ("input ", 1, "m_axi_gmem_bvalid"), ("output", 1, "m_axi_gmem_bready"),
    ]
    lines = []
    for i, (direction, width, name) in enumerate(rows):
        rng = f"[{width - 1}:0] " if width > 1 else ""
        sep = "," if i < len(rows) - 1 else ""
        lines.append(f"    {direction} logic {rng}{name}{sep}")
    return "\n".join(lines)


UNIT_PORTS = ("clk", "rst_n", "start", "done", "cfg_base", "cfg_len", "cfg_user", "tbl_addr",
              "tbl_data", "req_valid", "req_ready", "req_addr", "req_beats", "req_tag",
              "rsp_valid", "rsp_ready", "rsp_data", "rsp_tag", "rsp_last", "out_valid",
              "out_ready", "out_data", "out_last")
SLICED = {"start": 1, "done": 1, "req_valid": 1, "req_ready": 1, "req_addr": "`MP_ADDR_W",
          "req_beats": "`MP_BEATS_W", "req_tag": "`MP_TAG_W", "rsp_valid": 1, "rsp_ready": 1,
          "out_valid": 1, "out_ready": 1, "out_data": "`MP_OUT_W", "out_last": 1,
          "tbl_addr": "`MP_TBL_AW"}


def _unit_instance(k: int, unit: str, rst_ni: bool = False) -> str:
    conns = []
    for port in UNIT_PORTS:
        if port in SLICED:
            w = SLICED[port]
            sig = f"u_{port}[{k}]" if w == 1 else f"u_{port}[{w}*{k}+:{w}]"
        else:
            sig = port
        conns.append(f"      .{port}({sig})")
        if port == "rst_n" and rst_ni:  # harness/reset.py: only to a unit that has the port
            conns.append(f"      .{reset.PORT}({reset.PORT})")
    return f"  {unit} u_unit{k} (\n" + ",\n".join(conns) + "\n  );\n"


MAX_UNITS = 15  # the 4-bit unit count of the GEOMETRY register (mp_csr.sv, model/csr.py)


def generate_top(name: str, units: list[str], p: dict[str, Any],
                 rst_ni_units: Collection[str] | None = None) -> str:
    """The kernel top ``name`` with ``units`` behind the unit select (unit k = UNIT_SEL k).
    ``rst_ni_units``: the units with an ``rst_ni`` port (``harness/reset.py``), connected to
    ``mp_control``'s registered reset; None: those among the built-in units."""
    if rst_ni_units is None:
        rst_ni_units = reset.units_taking_rst_ni(units, unit_sources(units))
    if not 1 <= len(units) <= MAX_UNITS:
        raise ValueError(f"a kernel holds 1..{MAX_UNITS} units: GEOMETRY reports the count in "
                         "4 bits ([23:20], mp_csr.sv); 16 would spill into N_COUNTERS")
    n = len(units)
    unit_list = ", ".join(f"{k} {u}" for k, u in enumerate(units))
    vec = "\n".join(
        f"  logic [{'N_UNITS' if w == 1 else f'N_UNITS*{w}'}-1:0] u_{port};"
        for port, w in SLICED.items()
    )
    checks = " || ".join([
        f"`MP_ADDR_W != {p['ADDR_W']}", f"`MP_BEAT_W != {p['BEAT_W']}",
        f"`MP_TAG_W != {p['TAG_W']}", f"`MP_BEAT_BYTES != {p['BEAT_BYTES']}",
        f"`MP_OUT_W != {p['OUT_W']}",
    ])
    return f"""// GENERATED by agentsparse.harness.memory_path.kernel; never edit by hand.
// Module:     {name}
// Function:   Memory-path kernel top: the wrapper (mp_control, mp_datapath) and the units
//             {unit_list} behind the unit select (UNIT_SEL register).
// Golden:     none (structural)
// Latency:    as mp_control and mp_datapath
// Interfaces: control AW [stream]: s_axi_control_aw* (AXI-Lite slave, user-managed
//               registers, model/csr.py);
//             control W [stream]: s_axi_control_w*;
//             control B [stream]: s_axi_control_b*;
//             control AR [stream]: s_axi_control_ar*;
//             control R [stream]: s_axi_control_r*;
//             gmem AR [stream]: m_axi_gmem_ar* (AXI4 master: unit reads);
//             gmem R [stream]: m_axi_gmem_r*;
//             gmem AW [stream]: m_axi_gmem_aw* (drain writes);
//             gmem W [stream]: m_axi_gmem_w*;
//             gmem B [stream]: m_axi_gmem_b*
// Parameters: literal port widths from model/config.py, checked against mp_params.svh
`include "mp_params.svh"

module {name} (
{_ports(p)}
);

  localparam int unsigned N_UNITS = {n};  // units behind the select

  if ({checks}) begin : gen_check_widths
    $error("{name}: literal port widths out of sync with mp_params.svh");
  end

  logic clk, rst_n, start, run, done, out_fire, drain_idle, csum_idle;
  logic rst_ni;  // mp_control's copy of rst_n: the units' vendored cells (harness/reset.py)
  logic [1:0] mode;
  logic [`MP_SEL_W-1:0] unit_sel;
  logic [`MP_PATTERN_W-1:0] pattern;
  logic [`MP_ADDR_W-1:0] cfg_base, out_base, req_addr;
  logic [`MP_LEN_W-1:0] cfg_len;
  logic [`MP_CFG_W-1:0] cfg_user;
  logic [`MP_TBL_AW-1:0] tbl_addr;
  logic [`MP_TBL_DW-1:0] tbl_data;
  logic req_valid, req_ready, rsp_valid, rsp_ready, rsp_last, out_valid, out_ready, out_last;
  logic [`MP_BEATS_W-1:0] req_beats;
  logic [`MP_TAG_W-1:0] req_tag, rsp_tag;
  logic [`MP_BEAT_W-1:0] rsp_data;
  logic [`MP_OUT_W-1:0] out_data;
  logic [`MP_OCC_W-1:0] occupancy;
  logic [`MP_CSUM_W-1:0] checksum;
{vec}

  assign clk = ap_clk;
  assign m_axi_gmem_awid = '0;

  mp_control #(
      .N_UNITS(N_UNITS)
  ) u_control (
      .clk,
      .ap_rst_n,
      .rst_n,
      .rst_ni,
      .s_awvalid(s_axi_control_awvalid),
      .s_awready(s_axi_control_awready),
      .s_awaddr (s_axi_control_awaddr),
      .s_wvalid (s_axi_control_wvalid),
      .s_wready (s_axi_control_wready),
      .s_wdata  (s_axi_control_wdata),
      .s_wstrb  (s_axi_control_wstrb),
      .s_bvalid (s_axi_control_bvalid),
      .s_bready (s_axi_control_bready),
      .s_bresp  (s_axi_control_bresp),
      .s_arvalid(s_axi_control_arvalid),
      .s_arready(s_axi_control_arready),
      .s_araddr (s_axi_control_araddr),
      .s_rvalid (s_axi_control_rvalid),
      .s_rready (s_axi_control_rready),
      .s_rdata  (s_axi_control_rdata),
      .s_rresp  (s_axi_control_rresp),
      .start,
      .run,
      .mode,
      .unit_sel,
      .cfg_base,
      .out_base,
      .cfg_len,
      .cfg_user,
      .pattern,
      .tbl_addr,
      .tbl_data,
      .done,
      .drain_idle,
      .csum_idle,
      .req_fire (req_valid && req_ready),
      .req_beats,
      .rsp_fire (rsp_valid && rsp_ready),
      .req_stall(req_valid && !req_ready),
      .rsp_stall(rsp_valid && !rsp_ready),
      .out_fire,
      .out_stall(out_valid && !out_ready),
      .occupancy,
      .checksum
  );

  mp_datapath u_datapath (
      .clk,
      .rst_n,
      .start,
      .run,
      .mode,
      .pattern,
      .out_base,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .m_arvalid(m_axi_gmem_arvalid),
      .m_arready(m_axi_gmem_arready),
      .m_araddr (m_axi_gmem_araddr),
      .m_arlen  (m_axi_gmem_arlen),
      .m_arid   (m_axi_gmem_arid),
      .m_arsize (m_axi_gmem_arsize),
      .m_arburst(m_axi_gmem_arburst),
      .m_rvalid (m_axi_gmem_rvalid),
      .m_rready (m_axi_gmem_rready),
      .m_rdata  (m_axi_gmem_rdata),
      .m_rid    (m_axi_gmem_rid),
      .m_rlast  (m_axi_gmem_rlast),
      .m_awvalid(m_axi_gmem_awvalid),
      .m_awready(m_axi_gmem_awready),
      .m_awaddr (m_axi_gmem_awaddr),
      .m_awlen  (m_axi_gmem_awlen),
      .m_awsize (m_axi_gmem_awsize),
      .m_awburst(m_axi_gmem_awburst),
      .m_wvalid (m_axi_gmem_wvalid),
      .m_wready (m_axi_gmem_wready),
      .m_wdata  (m_axi_gmem_wdata),
      .m_wstrb  (m_axi_gmem_wstrb),
      .m_wlast  (m_axi_gmem_wlast),
      .m_bvalid (m_axi_gmem_bvalid),
      .m_bready (m_axi_gmem_bready),
      .occupancy,
      .out_fire,
      .checksum,
      .drain_idle,
      .csum_idle
  );

  mp_unit_select #(
      .N_UNITS(N_UNITS)
  ) u_select (
      .sel(unit_sel),
      .start,
      .done,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .tbl_addr,
{",".join(chr(10) + f"      .u_{port}" for port in SLICED)[1:]}
  );

{"".join(_unit_instance(k, u, u in rst_ni_units) for k, u in enumerate(units))}
  logic unused_rst_ni;  // no unit may take it
  assign unused_rst_ni = rst_ni;

endmodule : {name}
"""


def write_build(build_dir: str | Path, name: str, units: list[str],
                overrides: dict[str, Any] | None = None,
                extra_sources: Iterable[str | Path] = ()) -> dict[str, Any]:
    """Write ``gen/mp_params.svh`` and ``gen/<name>.sv`` into ``build_dir``; returns the
    effective parameters, the include directory and the top file. ``extra_sources``: the
    files of units that are not built in (to find the ones taking ``rst_ni``)."""
    p = config.params(overrides)
    gen = Path(build_dir) / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    config.emit(gen, overrides)
    top = gen / f"{name}.sv"
    rst_ni_units = reset.units_taking_rst_ni(units, unit_sources(units, list(extra_sources)))
    top.write_text(generate_top(name, units, p, rst_ni_units))
    return {"params": p, "include_dir": gen, "top_file": top}
