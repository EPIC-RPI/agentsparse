"""Writes the synthetic inputs of the ``asp floorplan`` tests beside it.

Everything here is invented for the tests: a three-SLR part with a 2 x 6 clock-region
grid, its calibration files in the layout ``hwtools/tcl/floorplan_calibrate.tcl`` writes,
a small hierarchical utilization report in Vivado's table layout, and a six-task kernel
``toy_kernel`` as a TAPA work directory (``graph.json``, ``report.json``, ``hdl/``) whose
top level follows the layout of TAPA's generated tops (the shape ``asp floorplan apply``
rewrites), with stub modules for an elaboration check. Its hard cases: an instance name
that ends another's (``x_store_0``, instantiated before ``store_0``), a FIFO name that starts
another's (``e``, ``e_tail``), a FIFO array element (``f[0]``), a 64-bit scalar, a
crossing of two SLRs downward, a custom-RTL task and an async_mmap adapter. Beside it,
``sim/``: a five-task kernel ``sim_kernel`` with behavioural tasks, FIFOs, relay stations
and kernel FSM, simulated before and after ``apply`` (tests/test_floorplan_function.py).
``tests/test_floorplan_*.py`` regenerate them and compare, so the committed files are this
script's output::

    python tests/data/floorplan/gen.py            # rewrites every file

The constants below are what the tests take their expected values from.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART = "xcsyn3-test-1-e"
SHELL = "synthetic_syn3_shell_202601_1"
CAL_DCP = "impl_1/level0_wrapper_routed.dcp"
COLS, ROWS, SLRS = 2, 6, 3
SLICES, RAMB18, URAM, DSP = 1000, 48, 8, 60  # per clock region of the dynamic region
# what the platform's logic holds per clock region, by SLR: LUT, FF, B36, B18, URAM, DSP
PLATFORM = {0: (3000, 5000, 4, 2, 0, 0), 1: (200, 400, 0, 0, 0, 0), 2: (100, 300, 0, 0, 0, 0)}
# the platform's LUT cells exceed its LUT positions by this many per clock region (the
# halves of fractured LUTs); the positions are PLATFORM's LUT column
LUT_PAIRS = 40
KERNEL_CELL = "level0_i/ulp/toy_kernel/inst"
# task -> (module, LUT, FF, BRAM18, URAM, DSP) as routed (the report) and HLS's estimate
TASKS = {"load_0": ("load", 4000, 5000, 4, 0, 0), "scale_0": ("scale", 7000, 6000, 2, 0, 8),
         "scale_1": ("scale", 7000, 6000, 2, 0, 8), "mix_0": ("mix", 5000, 4000, 6, 1, 4),
         "x_store_0": ("x_store", 1000, 1200, 0, 0, 0),  # its name ends store_0's
         "store_0": ("store", 3000, 3000, 2, 0, 0)}
HLS_SCALE = 1.25  # HLS's estimate is this much above the routed area
# mix is custom RTL (templates_info.json): HLS's estimate of it is its stub's
CUSTOM = {"mix": (64, 3, 0, 0, 0)}
# memory-mapped arguments: task -> (argument, category, memory, width)
PORTS = {"load_0": ("src", "mmap", "HBM[0]", 64), "mix_0": ("tbl", "async_mmap", "HBM[1]", 64),
         "store_0": ("dst", "mmap", "DDR[1]", 64)}
# scalars by task: (name, width); load_0 takes none, mix_0 a 64-bit one besides n
SCALARS = {i: [("n", 32)] for i in TASKS if i != "load_0"}
SCALARS["mix_0"] = [("n", 32), ("base", 64)]
SCALAR = "n"
FIFOS = {"a": ("load_0", "scale_0", 64), "b": ("load_0", "scale_1", 64),
         "c": ("scale_0", "mix_0", 32), "d": ("scale_1", "mix_0", 32),
         "e": ("mix_0", "store_0", 128), "f[0]": ("mix_0", "x_store_0", 32),
         "e_tail": ("store_0", "x_store_0", 16)}
# each task's stream parameters (the same names for every instance of a module) -> FIFO
STREAMS = {"load_0": {"out0": "a", "out1": "b"}, "scale_0": {"in": "a", "out": "c"},
           "scale_1": {"in": "b", "out": "d"}, "mix_0": {"in0": "c", "in1": "d", "out": "e",
                                                         "out1": "f[0]"},
           "x_store_0": {"in0": "f[0]", "in1": "e_tail"},
           "store_0": {"in": "e", "out": "e_tail"}}
# the floorplan the apply tests use: crossings of one and two SLRs up and down, an
# intra-SLR FIFO
FLOORPLAN = {"load_0": 0, "scale_0": 1, "scale_1": 2, "mix_0": 2, "x_store_0": 0,
             "store_0": 1}
MEMORY = "HBM=0,DDR[0]=0,DDR[1]=1"


def W(name: str) -> str:
    """TAPA's instance and wire name of a FIFO: ``f[0]`` -> ``f_0``."""
    m = re.fullmatch(r"(\w+)\[(\d+)\]", name)
    return f"{m[1]}_{m[2]}" if m else name


def cr_tsv() -> str:
    head = ("#cr\tslr\tregion\tslices\tramb18\turam\tdsp\tplat_lut\tplat_ff\tplat_b36\t"
            "plat_b18\tplat_uram\tplat_dsp\tkern_lut\tkern_ff\tkern_b36\tkern_b18\tkern_uram"
            "\tkern_dsp\tplat_lut_pos\tkern_lut_pos")
    rows = [head]
    for x in range(COLS):
        for y in range(ROWS):
            s = y // (ROWS // SLRS)
            p = PLATFORM[s]
            rows.append("\t".join(map(str, [f"X{x}Y{y}", f"SLR{s}", f"pblock_dynamic_SLR{s}",
                                            SLICES, RAMB18, URAM, DSP,
                                            p[0] + LUT_PAIRS, *p[1:], 1, 2, 0, 0, 0, 0,
                                            p[0], 1])))
    return "\n".join(rows) + "\n"


def pblocks_tsv() -> str:
    lines = ["pblock_dynamic_region\t\tCLOCKREGION_X0Y0:CLOCKREGION_X1Y5"]
    per = ROWS // SLRS
    for s in range(SLRS):
        lines.append(f"pblock_dynamic_SLR{s}\tpblock_dynamic_region\t"
                     f"CLOCKREGION_X0Y{s * per}:CLOCKREGION_X1Y{s * per + per - 1}")
    lines.append("pblock_static\t\tCLOCKREGION_X1Y0:CLOCKREGION_X1Y0")
    return "\n".join(lines) + "\n"


def tasks_rpt() -> str:
    cols = ["Instance", "Module", "PR Attribute", "Total PPLOCs", "Total LUTs", "Logic LUTs",
            "LUTRAMs", "SRLs", "FFs", "RAMB36", "RAMB18", "URAM", "DSP Blocks"]
    def row(name: str, depth: int, mod: str, lut: int, ff: int, b18: int, ur: int,
            dsp: int) -> str:
        cells = [" " * (2 * depth) + name, mod, "Reconfigurable" if depth else "", "-",
                 lut, lut - 10, 5, 5, ff, b18 // 2, b18 % 2, ur, dsp]
        return "| " + " | ".join(str(c) for c in cells) + " |"
    tot = [sum(t[i] for t in TASKS.values()) for i in range(1, 6)]
    lines = ["Copyright (c) synthetic report for the asp floorplan tests", "",
             "1. Utilization by Hierarchy", "---------------------------", "",
             "+" + "-" * 40 + "+", "| " + " | ".join(cols) + " |", "+" + "-" * 40 + "+",
             row("inst", 0, "ulp_toy_kernel", *tot),
             row("inst", 1, "ulp_toy_kernel", *tot),
             row("(inst)", 2, "ulp_toy_kernel", 5, 3, 0, 0, 0)]
    for name, (mod, *area) in TASKS.items():
        lines.append(row(name, 2, f"ulp_toy_kernel_{mod}", *area))
    lines.append(row("a", 2, "ulp_toy_kernel_fifo", 30, 20, 0, 0, 0))
    lines.append("+" + "-" * 40 + "+")
    return "\n".join(lines) + "\n"


def connectivity() -> str:
    lines = [f"platform={SHELL}", "[connectivity]", "nk=toy_kernel:1:toy_kernel"]
    for arg, _cat, mem, _w in PORTS.values():
        lines.append(f"sp=toy_kernel.{arg}:{mem}")
    return "\n".join(lines) + "\n"


def graph_json() -> dict:
    tasks: dict = {}
    for inst, (mod, *_a) in TASKS.items():
        args = {}
        if inst in PORTS:
            arg, cat, _m, _w = PORTS[inst]
            args[arg] = {"arg": arg, "cat": cat}
        for name, _w in SCALARS.get(inst, []):
            args[name] = {"arg": name, "cat": "scalar"}
        for param, f in STREAMS[inst].items():
            out = FIFOS[f][0] == inst
            args[param] = {"arg": f, "cat": "ostream" if out else "istream"}
        tasks.setdefault(mod, []).append({"args": args, "step": 0})
    def ref(i: str) -> list:
        mod, n = i.rsplit("_", 1)
        return [mod, int(n)]
    fifos = {f: {"consumed_by": ref(c), "depth": 2, "produced_by": ref(p)}
             for f, (p, c, _w) in FIFOS.items()}
    fifos["host_in"] = {"consumed_by": ["load", 0]}  # a top port's stream: no FIFO instance
    ports = [{"cat": cat, "name": arg, "type": "uint64_t*", "width": w}
             for arg, cat, _m, w in PORTS.values()]
    ports += [{"cat": "scalar", "name": "n", "type": "int", "width": 32},
              {"cat": "scalar", "name": "base", "type": "uint64_t", "width": 64}]
    return {"cflags": [], "top": "toy_kernel",
            "tasks": {"toy_kernel": {"code": "", "fifos": fifos, "level": "upper",
                                     "ports": ports, "target": "hls", "tasks": tasks}}}


def report_json() -> dict:
    mods: dict = {}
    for _inst, (mod, *area) in TASKS.items():
        m = mods.setdefault(mod, {"count": 0, "area": {"source": "hls", "total": {
            "BRAM_18K": 0, "DSP": 0, "FF": 0, "LUT": 0, "URAM": 0}}})
        m["count"] += 1
        tot = m["area"]["total"]
        for k, v, stub in zip(("LUT", "FF", "BRAM_18K", "URAM", "DSP"), area,
                              CUSTOM.get(mod, (None,) * 5), strict=True):
            tot[k] += stub if stub is not None else int(v * HLS_SCALE)
    return {"schema": "synthetic", "name": "toy_kernel", "area": {"breakdown": mods}}


def _task_inst(inst: str) -> str:
    mod = TASKS[inst][0]
    ports = ["  .ap_clk(ap_clk),", "  .ap_rst_n(ap_rst_n),",
             f"  .ap_start({inst}__ap_start),", f"  .ap_done({inst}__ap_done),",
             f"  .ap_idle({inst}__ap_idle),", f"  .ap_ready({inst}__ap_ready),"]
    for name, _w in SCALARS.get(inst, []):
        ports.append(f"  .{name}({inst}___{name}__q0),")
    if inst in PORTS and PORTS[inst][1] == "mmap":
        ports.append(f"  .m_axi_{PORTS[inst][0]}_ARADDR(m_axi_{PORTS[inst][0]}_ARADDR),")
    if inst in PORTS and PORTS[inst][1] == "async_mmap":
        a = PORTS[inst][0]
        ports.append(f"  .{a}_read_addr_din({a}_read_addr__din),")
    for param, f in STREAMS[inst].items():
        w = W(f)
        if FIFOS[f][0] == inst:
            ports += [f"  .{param}_s_din({w}__din),", f"  .{param}_s_full_n({w}__full_n),",
                      f"  .{param}_s_write({w}__write),"]
        else:
            ports += [f"  .{param}_s_dout({w}__dout),", f"  .{param}_s_empty_n({w}__empty_n),",
                      f"  .{param}_s_read({w}__read),"]
    ports[-1] = ports[-1].rstrip(",")
    return f"  \n{mod}\n{inst}\n(\n" + "\n".join(ports) + "\n);"


def _fifo_inst(name: str) -> str:
    w, f = FIFOS[name][2], W(name)
    return (f"  \nfifo\n#(\n  .DATA_WIDTH({w} - 0 + 1),\n  .ADDR_WIDTH(1),\n  .DEPTH(2)\n)\n"
            f"{f}\n(\n  .clk(ap_clk),\n  .reset(~ap_rst_n),\n  .if_dout({f}__dout),\n"
            f"  .if_empty_n({f}__empty_n),\n  .if_read({f}__read),\n  .if_read_ce(1'b1),\n"
            f"  .if_din({f}__din),\n  .if_full_n({f}__full_n),\n  .if_write({f}__write),\n"
            f"  .if_write_ce(1'b1)\n);")


def top_v() -> str:
    io = ["ap_clk", "ap_rst_n", "ap_start", "ap_done", "ap_idle", "ap_ready", SCALAR,
          "base", "m_axi_src_ARADDR", "m_axi_tbl_ARADDR", "m_axi_dst_ARADDR"]
    lines = ["// synthetic top in the layout of a TAPA-generated top (asp floorplan tests)",
             "`timescale 1 ns / 1 ps", "", "module toy_kernel (", "  " + ",\n  ".join(io),
             ");", "  input ap_clk;", "  input ap_rst_n;", "  input ap_start;",
             "  output ap_done;", "  output ap_idle;", "  output ap_ready;",
             f"  input [31:0] {SCALAR};", "  input [63:0] base;",
             "  output [63:0] m_axi_src_ARADDR;",
             "  output [63:0] m_axi_tbl_ARADDR;", "  output [63:0] m_axi_dst_ARADDR;",
             "  wire ap_rst_n_inv;", "  wire [31:0] scalar_n;"]
    for name, (_p, _c, w) in FIFOS.items():
        f = W(name)
        lines += [f"  wire [{w}:0] {f}__din;", f"  wire [{w}:0] {f}__dout;",
                  f"  wire {f}__empty_n;", f"  wire {f}__full_n;", f"  wire {f}__read;",
                  f"  wire {f}__write;"]
    for inst in TASKS:
        for name, w in SCALARS.get(inst, []):
            lines.append(f"  wire [{w - 1}:0] {inst}___{name}__q0;")
        lines += [f"  wire {inst}__ap_start;", f"  wire {inst}__ap_ready;",
                  f"  wire {inst}__ap_done;", f"  wire {inst}__ap_idle;"]
    lines += ["  wire [63:0] tbl_read_addr__din;", "  wire [63:0] m_axi_src_xbar_ARADDR;",
              "  assign ap_rst_n_inv = ~ap_rst_n;",
              "toy_kernel_control_s_axi #(", "    .C_S_AXI_ADDR_WIDTH( 6 ),",
              "    .C_S_AXI_DATA_WIDTH( 32 ))", "control_s_axi_U(", "    .ACLK(ap_clk),",
              "    .ARESET(ap_rst_n_inv),", f"    .{SCALAR}(scalar_n)", ");"]
    for f in FIFOS:
        lines.append(_fifo_inst(f))
    for inst in TASKS:
        lines.append(_task_inst(inst))
    lines += ["  \nasync_mmap\n#(\n  .DataWidth(64),\n  .AddrWidth(64)\n)\ntbl__m_axi\n(\n"
              "  .clk(ap_clk),\n  .rst(~ap_rst_n),\n  .read_addr_din(tbl_read_addr__din),\n"
              "  .m_axi_ARADDR(m_axi_tbl_ARADDR)\n);",
              "  \naxi_crossbar_2x1\n#(\n  .DATA_WIDTH(64)\n)\naxi_crossbar_2x1__src\n(\n"
              "  .clk(ap_clk),\n  .rst(ap_rst_n_inv),\n  .s_araddr(m_axi_src_xbar_ARADDR),\n"
              "  .m_araddr(m_axi_src_ARADDR)\n);",
              "  \ntoy_kernel_fsm\n__tapa_fsm_unit\n(\n  .ap_clk(ap_clk),\n"
              "  .ap_rst_n(ap_rst_n),\n  .ap_start(ap_start),\n  .ap_done(ap_done),\n"
              "  .ap_idle(ap_idle),\n  .ap_ready(ap_ready),\n"
              f"  .{SCALAR}(scalar_n),\n  .base(base),\n"
              + "".join(f"  .{i}__ap_start({i}__ap_start),\n  .{i}__ap_ready({i}__ap_ready),\n"
                        f"  .{i}__ap_done({i}__ap_done),\n  .{i}__ap_idle({i}__ap_idle),\n"
                        + "".join(f"  .{i}___{s}__q0({i}___{s}__q0),\n"
                                  for s, _w in SCALARS.get(i, [])) for i in TASKS)
              + "  .m_axi_dst_ARADDR(m_axi_dst_ARADDR)\n);",
              "", "endmodule", ""]
    return "\n".join(lines)


def stubs_v() -> str:
    """Empty modules with the ports the top connects, for an elaboration check only."""
    out = ["// stubs of the synthetic top's children (asp floorplan tests): ports only",
           "/* verilator lint_off UNUSEDSIGNAL */", "/* verilator lint_off UNDRIVEN */"]
    fifo_ports = ("input clk, input reset, output [DATA_WIDTH-1:0] if_dout, output if_empty_n,"
                  " input if_read, input if_read_ce, input [DATA_WIDTH-1:0] if_din, "
                  "output if_full_n, input if_write, input if_write_ce")
    out.append(f"module fifo #(parameter DATA_WIDTH = 1, parameter ADDR_WIDTH = 1, "
               f"parameter DEPTH = 2) ({fifo_ports}); endmodule")
    out.append(f"module relay_station #(parameter DATA_WIDTH = 1, parameter ADDR_WIDTH = 1, "
               f"parameter DEPTH = 2, parameter LEVEL = 2) ({fifo_ports}); endmodule")
    for inst, (mod, *_a) in TASKS.items():
        if inst.endswith("_1"):
            continue
        body = _task_inst(inst).split("(\n", 1)[1].rsplit("\n);", 1)[0]
        ports = []
        for ln in body.splitlines():
            name, net = ln.strip().rstrip(",")[1:].split("(", 1)
            net = net.rstrip(")")
            outp = name in ("ap_done", "ap_idle", "ap_ready") or name.endswith(
                ("_s_din", "_s_write", "_s_read", "ARADDR", "_din"))
            wide = net.endswith(("__din", "__dout", "__q0", "ARADDR"))
            ports.append(f"{'output' if outp else 'input'} {'[127:0] ' if wide else ''}{name}")
        out.append(f"module {mod} ({', '.join(ports)}); endmodule")
    out.append("module async_mmap #(parameter DataWidth = 1, parameter AddrWidth = 1) (input clk,"
               " input rst, input [63:0] read_addr_din, output [63:0] m_axi_ARADDR); endmodule")
    out.append("module axi_crossbar_2x1 #(parameter DATA_WIDTH = 1) (input clk, input rst, "
               "input [63:0] s_araddr, output [63:0] m_araddr); endmodule")
    out.append("module toy_kernel_control_s_axi #(parameter C_S_AXI_ADDR_WIDTH = 1, parameter "
               "C_S_AXI_DATA_WIDTH = 1) (input ACLK, input ARESET, output [31:0] n); endmodule")
    fsm = ["input ap_clk", "input ap_rst_n", "input ap_start", "output ap_done",
           "output ap_idle", "output ap_ready", "input [31:0] n", "input [63:0] base"]
    for i in TASKS:
        fsm += [f"output {i}__ap_start", f"input {i}__ap_ready", f"input {i}__ap_done",
                f"input {i}__ap_idle"]
        fsm += [f"output [{w - 1}:0] {i}___{s}__q0" for s, w in SCALARS.get(i, [])]
    fsm.append("output [63:0] m_axi_dst_ARADDR")
    out.append(f"module toy_kernel_fsm ({', '.join(fsm)}); endmodule")
    return "\n".join(out) + "\n"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def floorplan_json(graph_text: str, conn_text: str) -> str:
    """A floorplan as solve writes it, with the digests of this graph and connectivity."""
    return json.dumps({"format": "agentsparse-floorplan/1", "top": "toy_kernel",
                       "slr": FLOORPLAN,
                       "inputs": {"graph": {"path": "tapa_work/graph.json",
                                            "sha256": sha(graph_text)},
                                  "connectivity": {"path": "link.ini",
                                                   "sha256": sha(conn_text)}}},
                      indent=1) + "\n"


def files() -> dict[str, str]:
    graph = json.dumps(graph_json(), indent=1, sort_keys=True) + "\n"
    return {**sim_files(), "cal/floorplan_cr.tsv": cr_tsv(),
            "cal/floorplan_pblocks.tsv": pblocks_tsv(),
            "cal/floorplan_meta.tsv": f"part\t{PART}\nscope\t{KERNEL_CELL}\n"
                                      f"dcp\t{CAL_DCP}\nshell\t{SHELL}\n",
            "cal/floorplan_tasks.rpt": tasks_rpt(), "link.ini": connectivity(),
            "tapa_work/graph.json": graph,
            "tapa_work/report.json": json.dumps(report_json(), indent=1, sort_keys=True) + "\n",
            "tapa_work/templates_info.json": json.dumps(
                {m: ["input ap_clk;", "input ap_rst_n;"] for m in CUSTOM}, indent=1) + "\n",
            "tapa_work/hdl/toy_kernel.v": top_v(), "stubs.v": stubs_v(),
            "floorplan.json": floorplan_json(graph, connectivity())}


# ── sim/: a small kernel simulated before and after apply ────────────────────────────────

SIM_ITEMS = 6  # words per job and task
# task -> (module, kind); kinds in sim_lib_v
SIM_TASKS = {"gen_0": ("gen", "src"), "dbl_0": ("dbl", "map2"), "pad_0": ("pad", "addk"),
             "add_0": ("add", "sum2"), "out_0": ("out", "sink")}
SIM_FIFOS = {"a": ("gen_0", "dbl_0"), "d": ("gen_0", "add_0"), "b": ("dbl_0", "pad_0"),
             "c": ("pad_0", "add_0"), "e": ("add_0", "out_0")}
SIM_STREAMS = {"gen_0": {"o0": "a", "o1": "d"}, "dbl_0": {"i": "a", "o": "b"},
               "pad_0": {"i": "b", "o": "c"}, "add_0": {"i0": "c", "i1": "d", "o": "e"},
               "out_0": {"i": "e"}}
# crossings of one SLR up, two up, two down, and an intra-SLR FIFO (b)
SIM_FLOORPLAN = {"gen_0": 0, "dbl_0": 1, "pad_0": 1, "add_0": 2, "out_0": 0}


def sim_expected(k: int) -> list[int]:
    """One job's outputs: gen emits k + i to both of its streams, dbl doubles, pad adds
    k, add sums its two inputs: 2 (k + i) + k + (k + i)."""
    return [4 * k + 3 * i for i in range(SIM_ITEMS)]


def sim_graph() -> dict:
    tasks: dict = {}
    for inst, (mod, _kind) in SIM_TASKS.items():
        args = {"k": {"arg": "k", "cat": "scalar"}}
        for param, f in SIM_STREAMS[inst].items():
            args[param] = {"arg": f, "cat": "ostream" if SIM_FIFOS[f][0] == inst
                           else "istream"}
        tasks.setdefault(mod, []).append({"args": args, "step": 0})
    fifos = {f: {"consumed_by": [c[:-2], 0], "depth": 2, "produced_by": [p[:-2], 0]}
             for f, (p, c) in SIM_FIFOS.items()}
    return {"cflags": [], "top": "sim_kernel",
            "tasks": {"sim_kernel": {"code": "", "fifos": fifos, "level": "upper",
                                     "ports": [{"cat": "scalar", "name": "k", "type": "int",
                                                "width": 32}],
                                     "target": "hls", "tasks": tasks}}}


def sim_report() -> dict:
    return {"schema": "synthetic", "name": "sim_kernel", "area": {"breakdown": {
        m: {"count": 1, "area": {"source": "hls", "total": {
            "BRAM_18K": 0, "DSP": 0, "FF": 100, "LUT": 100, "URAM": 0}}}
        for m, _k in SIM_TASKS.values()}}}


def sim_top_v() -> str:
    lines = ["// synthetic simulated top in the layout of a TAPA-generated top (asp floorplan)",
             "`timescale 1 ns / 1 ps", "", "module sim_kernel (",
             "  ap_clk,\n  ap_rst_n,\n  ap_start,\n  ap_done,\n  ap_idle,\n  ap_ready,\n  k,\n"
             "  res_data,\n  res_valid,\n  res_ready", ");", "  input ap_clk;",
             "  input ap_rst_n;", "  input ap_start;", "  output ap_done;", "  output ap_idle;",
             "  output ap_ready;", "  input [31:0] k;", "  output [32:0] res_data;",
             "  output res_valid;", "  input res_ready;", "  wire ap_rst_n_inv;",
             "  wire [31:0] k_ctl;"]
    for f in SIM_FIFOS:
        lines += [f"  wire [32:0] {f}__din;", f"  wire [32:0] {f}__dout;",
                  f"  wire {f}__empty_n;", f"  wire {f}__full_n;", f"  wire {f}__read;",
                  f"  wire {f}__write;"]
    for i in SIM_TASKS:
        lines += [f"  wire [31:0] {i}___k__q0;", f"  wire {i}__ap_start;",
                  f"  wire {i}__ap_ready;", f"  wire {i}__ap_done;", f"  wire {i}__ap_idle;"]
    lines += ["  assign ap_rst_n_inv = ~ap_rst_n;", "sim_kernel_control_s_axi #(",
              "    .C_S_AXI_ADDR_WIDTH( 6 ),", "    .C_S_AXI_DATA_WIDTH( 32 ))",
              "control_s_axi_U(", "    .ACLK(ap_clk),", "    .ARESET(ap_rst_n_inv),",
              "    .k_in(k),", "    .k(k_ctl)", ");"]
    for f in SIM_FIFOS:
        lines.append(f"  \nfifo\n#(\n  .DATA_WIDTH(32 - 0 + 1),\n  .ADDR_WIDTH(1),\n"
                     f"  .DEPTH(2)\n)\n{f}\n(\n  .clk(ap_clk),\n  .reset(~ap_rst_n),\n"
                     f"  .if_dout({f}__dout),\n  .if_empty_n({f}__empty_n),\n"
                     f"  .if_read({f}__read),\n  .if_read_ce(1'b1),\n  .if_din({f}__din),\n"
                     f"  .if_full_n({f}__full_n),\n  .if_write({f}__write),\n"
                     f"  .if_write_ce(1'b1)\n);")
    for i, (mod, kind) in SIM_TASKS.items():
        ports = ["  .ap_clk(ap_clk),", "  .ap_rst_n(ap_rst_n),", f"  .ap_start({i}__ap_start),",
                 f"  .ap_done({i}__ap_done),", f"  .ap_idle({i}__ap_idle),",
                 f"  .ap_ready({i}__ap_ready),", f"  .k({i}___k__q0),"]
        for param, f in SIM_STREAMS[i].items():
            if SIM_FIFOS[f][0] == i:
                ports += [f"  .{param}_s_din({f}__din),", f"  .{param}_s_full_n({f}__full_n),",
                          f"  .{param}_s_write({f}__write),"]
            else:
                ports += [f"  .{param}_s_dout({f}__dout),",
                          f"  .{param}_s_empty_n({f}__empty_n),", f"  .{param}_s_read({f}__read),"]
        if kind == "sink":
            ports += ["  .res_data(res_data),", "  .res_valid(res_valid),",
                      "  .res_ready(res_ready),"]
        ports[-1] = ports[-1].rstrip(",")
        lines.append(f"  \n{mod}\n{i}\n(\n" + "\n".join(ports) + "\n);")
    fsm = ["  .ap_clk(ap_clk),", "  .ap_rst_n(ap_rst_n),", "  .ap_start(ap_start),",
           "  .ap_done(ap_done),", "  .ap_idle(ap_idle),", "  .ap_ready(ap_ready),",
           "  .k(k_ctl),"]
    for i in SIM_TASKS:
        fsm += [f"  .{i}__ap_start({i}__ap_start),", f"  .{i}__ap_ready({i}__ap_ready),",
                f"  .{i}__ap_done({i}__ap_done),", f"  .{i}__ap_idle({i}__ap_idle),",
                f"  .{i}___k__q0({i}___k__q0),"]
    fsm[-1] = fsm[-1].rstrip(",")
    lines += ["  \nsim_kernel_fsm\n__tapa_fsm_unit\n(\n" + "\n".join(fsm) + "\n);", "",
              "endmodule", ""]
    return "\n".join(lines)


def _sim_task_v(mod: str, kind: str, params: dict[str, str], inst: str) -> str:
    ins = [p for p, f in params.items() if SIM_FIFOS[f][1] == inst]
    outs = [p for p, f in params.items() if SIM_FIFOS[f][0] == inst]
    decl = ["input ap_clk", "input ap_rst_n", "input ap_start", "output ap_done",
            "output ap_idle", "output ap_ready", "input [31:0] k"]
    for p in ins:
        decl += [f"input [32:0] {p}_s_dout", f"input {p}_s_empty_n", f"output {p}_s_read"]
    for p in outs:
        decl += [f"output [32:0] {p}_s_din", f"input {p}_s_full_n", f"output {p}_s_write"]
    if kind == "sink":
        decl += ["output [32:0] res_data", "output res_valid", "input res_ready"]
    can_in = " && ".join(f"{p}_s_empty_n" for p in ins) or "1'b1"
    can_out = " && ".join(f"{p}_s_full_n" for p in outs) or ("res_ready" if kind == "sink"
                                                              else "1'b1")
    x = {p: f"{p}_s_dout[31:0]" for p in ins}
    value = {"src": "kq + {24'd0, cnt}", "map2": f"{{{x.get('i', '0')}, 1'b0}}",
             "addk": f"{x.get('i', '0')} + kq",
             "sum2": f"{x.get('i0', '0')} + {x.get('i1', '0')}",
             "sink": x.get("i", "0")}[kind]
    body = [f"module {mod} ({', '.join(decl)});",
            "  reg [1:0] st;  // 0 idle, 1 run, 2 done",
            "  reg [7:0] cnt;", "  reg [31:0] kq;",
            "  wire run = (st == 2'd1);",
            f"  wire fire = run && {can_in} && {can_out};",
            f"  wire [31:0] v = {value};",
            "  assign ap_idle = (st == 2'd0);", "  assign ap_ready = ap_idle && ap_start;",
            "  assign ap_done = (st == 2'd2);"]
    for p in ins:
        body.append(f"  assign {p}_s_read = fire;")
    for p in outs:
        body += [f"  assign {p}_s_write = fire;", f"  assign {p}_s_din = {{1'b0, v}};"]
    if kind == "sink":
        body += ["  assign res_valid = run && " + can_in + ";",
                 "  assign res_data = {1'b0, v};"]
    body += ["  always @(posedge ap_clk) begin",
             "    if (!ap_rst_n) begin st <= 2'd0; cnt <= 8'd0; end",
             "    else if (st == 2'd0) begin if (ap_start) begin st <= 2'd1; cnt <= 8'd0; "
             "kq <= k; end end",
             f"    else if (st == 2'd1) begin if (fire) begin cnt <= cnt + 8'd1; "
             f"if (cnt == 8'd{SIM_ITEMS - 1}) st <= 2'd2; end end",
             "    else st <= 2'd0;", "  end", "endmodule"]
    return "\n".join(body)


def sim_lib_v() -> str:
    """Behavioural children of the simulated top: TAPA-shaped tasks (ap_ctrl_hs: ap_ready
    in the accepting cycle, ap_done one cycle per job), a first-word-fall-through FIFO and a
    relay station of the same ports (LEVEL cycles more latency, its capacity grown by the
    data in flight), the control block passing the scalar through, and a kernel FSM that
    starts every task, drops each start at its ap_ready and finishes when every task has
    been done once."""
    out = ["// behavioural modules of the simulated top (asp floorplan tests); invented here",
           "`timescale 1 ns / 1 ps",
           "/* verilator lint_off WIDTHEXPAND */", "/* verilator lint_off WIDTHTRUNC */",
           "/* verilator lint_off UNUSEDSIGNAL */", "/* verilator lint_off UNUSEDPARAM */",
           "/* verilator lint_off DECLFILENAME */", "/* verilator lint_off MULTITOP */",
           "/* verilator lint_off BLKSEQ */", "/* verilator lint_off UNDRIVEN */"]
    out.append("""module fifo #(parameter DATA_WIDTH = 1, parameter ADDR_WIDTH = 1,
               parameter DEPTH = 2) (
  input clk, input reset, output [DATA_WIDTH-1:0] if_dout, output if_empty_n,
  input if_read, input if_read_ce, input [DATA_WIDTH-1:0] if_din, output if_full_n,
  input if_write, input if_write_ce);
  reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];
  reg [7:0] rp, wp, cnt;
  assign if_empty_n = cnt != 0;
  assign if_full_n = cnt < DEPTH;
  assign if_dout = mem[rp];
  wire rd = if_read && if_empty_n;
  wire wr = if_write && if_full_n;
  always @(posedge clk) begin
    if (reset) begin rp <= 0; wp <= 0; cnt <= 0; end
    else begin
      if (wr) begin mem[wp] <= if_din; wp <= (wp == DEPTH - 1) ? 0 : wp + 1; end
      if (rd) rp <= (rp == DEPTH - 1) ? 0 : rp + 1;
      cnt <= cnt + wr - rd;
    end
  end
endmodule""")
    out.append("""module relay_station #(parameter DATA_WIDTH = 1, parameter ADDR_WIDTH = 1,
                       parameter DEPTH = 2, parameter LEVEL = 2) (
  input clk, input reset, output [DATA_WIDTH-1:0] if_dout, output if_empty_n,
  input if_read, input if_read_ce, input [DATA_WIDTH-1:0] if_din, output if_full_n,
  input if_write, input if_write_ce);
  localparam CAP = DEPTH + 2 * LEVEL;
  reg [DATA_WIDTH-1:0] pd [0:LEVEL-1];
  reg pv [0:LEVEL-1];
  reg [DATA_WIDTH-1:0] mem [0:CAP-1];
  reg [7:0] rp, wp, cnt, inflight;
  integer j;
  assign if_empty_n = cnt != 0;
  assign if_full_n = (cnt + inflight) < CAP;
  assign if_dout = mem[rp];
  wire rd = if_read && if_empty_n;
  wire wr = if_write && if_full_n;
  wire arrive = pv[LEVEL-1];
  always @(posedge clk) begin
    if (reset) begin
      rp <= 0; wp <= 0; cnt <= 0; inflight <= 0;
      for (j = 0; j < LEVEL; j = j + 1) pv[j] <= 1'b0;
    end else begin
      pv[0] <= wr; pd[0] <= if_din;
      for (j = 1; j < LEVEL; j = j + 1) begin pv[j] <= pv[j-1]; pd[j] <= pd[j-1]; end
      if (arrive) begin mem[wp] <= pd[LEVEL-1]; wp <= (wp == CAP - 1) ? 0 : wp + 1; end
      if (rd) rp <= (rp == CAP - 1) ? 0 : rp + 1;
      cnt <= cnt + arrive - rd;
      inflight <= inflight + wr - arrive;
    end
  end
endmodule""")
    out.append("""module sim_kernel_control_s_axi #(parameter C_S_AXI_ADDR_WIDTH = 1,
                                   parameter C_S_AXI_DATA_WIDTH = 1) (
  input ACLK, input ARESET, input [31:0] k_in, output [31:0] k);
  assign k = k_in;
endmodule""")
    for inst, (mod, kind) in SIM_TASKS.items():
        out.append(_sim_task_v(mod, kind, SIM_STREAMS[inst], inst))
    n = len(SIM_TASKS)
    decl = ["input ap_clk", "input ap_rst_n", "input ap_start", "output ap_done",
            "output ap_idle", "output ap_ready", "input [31:0] k"]
    for i in SIM_TASKS:
        decl += [f"output {i}__ap_start", f"input {i}__ap_ready", f"input {i}__ap_done",
                 f"input {i}__ap_idle", f"output [31:0] {i}___k__q0"]
    names = list(SIM_TASKS)
    ready = "{" + ", ".join(f"{i}__ap_ready" for i in reversed(names)) + "}"
    done = "{" + ", ".join(f"{i}__ap_done" for i in reversed(names)) + "}"
    body = [f"module sim_kernel_fsm ({', '.join(decl)});", "  reg run, done_q;",
            f"  reg [{n - 1}:0] st_q, dn_q;", "  reg [31:0] kq;",
            f"  wire [{n - 1}:0] rdy = {ready};", f"  wire [{n - 1}:0] dn = {done};",
            "  assign ap_done = done_q;", "  assign ap_ready = done_q;",
            "  assign ap_idle = !run;"]
    for b, i in enumerate(names):
        body += [f"  assign {i}__ap_start = st_q[{b}];", f"  assign {i}___k__q0 = kq;"]
    body += ["  always @(posedge ap_clk) begin",
             "    if (!ap_rst_n) begin run <= 1'b0; done_q <= 1'b0; st_q <= 0; dn_q <= 0; end",
             "    else begin",
             "      done_q <= 1'b0;",
             f"      if (!run) begin if (ap_start && !done_q) begin run <= 1'b1; "
             f"st_q <= {{{n}{{1'b1}}}}; dn_q <= 0; kq <= k; end end",
             "      else begin",
             "        st_q <= st_q & ~rdy;",
             "        dn_q <= dn_q | dn;",
             "        if (&(dn_q | dn)) begin run <= 1'b0; done_q <= 1'b1; st_q <= 0; end",
             "      end", "    end", "  end", "endmodule"]
    out.append("\n".join(body))
    return "\n\n".join(out) + "\n"


def sim_files() -> dict[str, str]:
    graph = json.dumps(sim_graph(), indent=1, sort_keys=True) + "\n"
    return {"sim/work/graph.json": graph,
            "sim/work/report.json": json.dumps(sim_report(), indent=1, sort_keys=True) + "\n",
            "sim/work/hdl/sim_kernel.v": sim_top_v(), "sim/lib.v": sim_lib_v(),
            "sim/floorplan.json": json.dumps(
                {"format": "agentsparse-floorplan/1", "top": "sim_kernel",
                 "hand_written": True, "slr": SIM_FLOORPLAN}, indent=1) + "\n"}


def main() -> int:
    for rel, text in files().items():
        p = HERE / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
