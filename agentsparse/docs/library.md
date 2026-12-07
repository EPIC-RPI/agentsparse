# The hardware library

`agentsparse/harness/lib/` holds the modules a study instantiates instead of writing:

- **our own** (`rtl/`): `asp_fifo`, `asp_ram_sdp`, `asp_width`, the sparse-ML datapath
  blocks `asp_adder_tree`, `asp_mac_lanes`, `asp_rom`, the histogram top-k trio
  `asp_histogram` -> `asp_kth_scan` -> `asp_tie_select` (two passes over a frame: count
  the magnitudes, find the k-th largest and the ties to keep, then keep exactly k in
  order, ties to the earlier element) and the burst address generator `asp_burst_cut`
  (a read cut at MAX_BURST and at page ends, at most MAX_OUT requests outstanding),
  and two arithmetic cells built on vendored ones, `asp_fx_stream` (a stream face on
  `fx_recip`/`fx_rsqrt`) and `asp_silu` (a SiLU over the whole input range, by the method
  of `fx_silu`); house style, each with a golden model in `model/` and a cocotb bench in
  `tb/`;
- **vendored open cells** (`third_party/`): a pinned, unmodified subset of PULP
  `common_cells` (v1.40.0) and `axi` (v0.39.11), Solderpad 0.51; and three fixed-point
  arithmetic cells of fable5_llm by Corey Hahn (MIT, pinned by commit: `fx_recip`,
  `fx_rsqrt`, `fx_silu`, below). Source, commit, licence obligations, the citation the
  `axi` authors ask for and the file list are in `third_party/THIRD_PARTY.md`. Known-good
  cells are preferred to ones we would write.

## Where each cell comes from

Every data sheet carries `origin`: ours (this repository, Apache-2.0, with what it builds
on when it builds on someone else's work), or vendored unmodified from a named repository
at a pinned tag or commit under its own licence (checked against `third_party/pin.json`
by `tests/test_lib_catalogue.py`, which also fails when a sheet lacks it). `asp lib list`
prints it in the second column, `asp lib show` on its second line. The table below is
`agentsparse.harness.lib.catalogue.origin_table()`; the same test fails when it is out of
date (regenerate it after adding a cell).

| Cell | Origin | Licence | Pin | Credit or basis |
|---|---|---|---|---|
| `asp_adder_tree` | ours | Apache-2.0 | this repository | - |
| `asp_burst_cut` | ours | Apache-2.0 | this repository | - |
| `asp_fifo` | ours | Apache-2.0 | this repository | - |
| `asp_fx_stream` | ours | Apache-2.0 | this repository | a valid/ready wrapper of the vendored fx_recip and fx_rsqrt (fable5_llm, Corey Hahn, MIT), which it instantiates unmodified |
| `asp_histogram` | ours | Apache-2.0 | this repository | - |
| `asp_kth_scan` | ours | Apache-2.0 | this repository | - |
| `asp_mac_lanes` | ours | Apache-2.0 | this repository | - |
| `asp_ram_sdp` | ours | Apache-2.0 | this repository | - |
| `asp_rom` | ours | Apache-2.0 | this repository | - |
| `asp_rst_bridge` | ours | Apache-2.0 | this repository | - |
| `asp_silu` | ours | Apache-2.0 | this repository | the method of the vendored fx_silu (fable5_llm, Corey Hahn, MIT): the 256-segment PWL sigmoid over [-16, 16), the Q12/Q15 formats, the interpolation and rounding; the RTL, the table (computed here from the definition) and the golden model are ours, and the knots are not capped and the output not clipped |
| `asp_tie_select` | ours | Apache-2.0 | this repository | - |
| `asp_width` | ours | Apache-2.0 | this repository | - |
| `axi_burst_splitter` | vendored, unmodified: https://github.com/pulp-platform/axi | SHL-0.51 | `v0.39.11` (42ca270) | PULP platform (ETH Zurich, University of Bologna) |
| `axi_cut` | vendored, unmodified: https://github.com/pulp-platform/axi | SHL-0.51 | `v0.39.11` (42ca270) | PULP platform (ETH Zurich, University of Bologna) |
| `axi_dw_converter` | vendored, unmodified: https://github.com/pulp-platform/axi | SHL-0.51 | `v0.39.11` (42ca270) | PULP platform (ETH Zurich, University of Bologna) |
| `axi_lite_regs` | vendored, unmodified: https://github.com/pulp-platform/axi | SHL-0.51 | `v0.39.11` (42ca270) | PULP platform (ETH Zurich, University of Bologna) |
| `axi_lite_xbar` | vendored, unmodified: https://github.com/pulp-platform/axi | SHL-0.51 | `v0.39.11` (42ca270) | PULP platform (ETH Zurich, University of Bologna) |
| `cdc_fifo_gray` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `counter` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `fall_through_register` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `fifo_v3` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `fx_recip` | vendored, unmodified: https://github.com/coreyhahn/fable5_llm | MIT | commit 5da450c (no tag) | Corey Hahn, fable5_llm (MIT; LICENSE kept beside the files) |
| `fx_rsqrt` | vendored, unmodified: https://github.com/coreyhahn/fable5_llm | MIT | commit 5da450c (no tag) | Corey Hahn, fable5_llm (MIT; LICENSE kept beside the files) |
| `fx_silu` | vendored, unmodified: https://github.com/coreyhahn/fable5_llm | MIT | commit 5da450c (no tag) | Corey Hahn, fable5_llm (MIT; LICENSE kept beside the files) |
| `lzc` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `popcount` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `rr_arb_tree` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `spill_register` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `stream_arbiter` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `stream_fifo` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `stream_fork` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `stream_join` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `stream_register` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |
| `sync` | vendored, unmodified: https://github.com/pulp-platform/common_cells | SHL-0.51 | `v1.40.0` (1281545) | PULP platform (ETH Zurich, University of Bologna) |

## Finding and using a module

```
asp lib list                         # every module, one line each
asp lib find skid timing             # ranked by name, function and keywords
asp lib show spill_register          # ports, parameters, handshake, latency, cost
asp lib snippet stream_fifo --set DEPTH=6   # a named-port instance to paste
asp lib verify [--fetch]             # vendored files against their pin
```

A study names the module in its RTL and never copies it: the flows add the library
sources a design instantiates, the packages they import and the vendored include
directories (`agentsparse.harness.lib.with_library`, `include_dirs`). The contract's
module plan says, per module, which library module it uses or why none fits.

Data sheets are `harness/lib/catalogue/<module>.json`; `ports` and `parameters` are
extracted from the source (`catalogue.refresh`), the cost under `measured` is written by
`python -m agentsparse.harness.lib.measure <module> --set P=V --steps yosys,vivado
--write` (Vivado out of context on the site part; host vendor slots apply). Every entry
names what it measured (`design`: a digest of the cell's sources and the files they
include, tool directive comments counted, the effective parameters with defaults filled
in, the tool's version, and `method_sha256`, the method digest); `--write` replaces the
entry of the same effective point,
tool and wrapping, and the merge tier fails on an entry whose sources or method have
changed since unless it is marked with the kind of change. The mutation record carries
the same, byte for byte, over the RTL, the bench, the golden model, the property files
and bench helpers bound in, and the mutant engine.

The method digest covers, per tool: the wrapper's entry function in `hwtools/synth.py`
(`yosys_xilinx`, `asap7_sta`) or `hwtools/vivado.py` (`ooc`, `find_fmax`) with every
function and constant of the same module it reaches by name; `hwtools/tcl/vivado_ooc.tcl`
for Vivado; for ASAP7 also the don't-use list (`ASAP7_DONT_USE`, `asap7_dont_use`,
`mark_dont_use`) and the corner and library setup in `asic/platform.py`
(`corner_libraries`, `DEFAULT_CORNER`, `CORNERS`, and what they reach there); and
measure's own `point_copy`, `register_wrapper` (wrapped entries) and `_vivado_numbers`.
It is a dump of the code without docstrings, comments or layout, the same on every Python
version. It does not cover: code in other modules than those listed (the launch layer
`hwtools/launch.py`, the site configuration `hwtools/site.py`, `lib.param_value`), names
reached through `getattr`, Tcl that `vivado_ooc.tcl` sources (`asp_nets.tcl`, report-only
today), the tool binaries themselves (their version is recorded beside, not compared), and
the few lines of `measure()` that copy the keys into the entry.

What the two marks mean for a reader choosing a cell (`asp lib show` prints both; each
count is capped by a number in `tests/test_lib_catalogue.py`, `STALE_LIMIT` and
`METHOD_CHANGED_LIMIT`, that is raised only by an explicit edit there):

- `(STALE: ...)`, mark `stale`: the number was measured on other hardware (the cell's
  sources or what they include have changed since, or what was measured is unknown). Do
  not use it as this cell's cost; re-measure (the command is in the mark).
- `(measured by older tooling: ...)`, mark `method_changed`: the number was measured on
  exactly these sources, by an older version of the wrapper code that runs the tool and
  reads its reports (which parts changed, and since which commit, are in the mark, with a
  judgement that none of the changes alters what a metric means; the commit ids of the
  shipped entries refer to pre-release development history that this repository does
  not carry). It is most likely still
  right; re-measure before quoting it as evidence. The dossier draws the same line for
  records (a changed design against a changed checker).

## What the flows do with a vendored cell

| Flow | Status |
|---|---|
| Verilator lint (`asp lint`) | finds the cells with `-y`; their own warnings are waived for files under `third_party/` only (`third_party/verilator_waivers.vlt`, each rule with its reason); house-style rules never read the vendored tree |
| Simulation (`asp regress` sim_rtl, the library runner) | same waiver file and include directories; the cells' assertions run under `--assert` |
| yosys estimate (`synth_fpga`) | read through `read_slang` (yosys' own parser rejects the cells) |
| Vivado OOC (`synth_fpga`) | reads them as they are |
| ASAP7 (`asp asic`, the pre-layout step of `hwtools.synth.asap7_sta`) | both run: the async-reset flops map to the platform's `ASYNC_DFFHx1` through ORFS's `DFF_LIB_FILE` knob (one library setup for both paths, `asic.platform.corner_libraries`), and reset recovery/removal slack is reported (`recovery_ps`, `removal_ps`); a design holding a vendored cell is elaborated through slang first for the ASIC yosys, which has no `read_slang` (`docs/asic.md`, section 2). Data sheets carry the pre-layout result at TT, 300 MHz (`tool: asap7`) |
| gate-level simulation, `asp equiv`, `asp mutate`, `asp doc` | not yet taught: they read with `read_verilog -sv` and need the include directories and `read_slang` (`hwtools.synth.yosys_reads`) |

The cells reset asynchronously from `rst_ni`, which must be a register's output (lint
S15): the `rst_ni` of the unit top's `asp_rst_bridge` (below), not the design's `rst_n`
itself (`asp lib snippet` shows the bridge). Verilator then reports the reset net as
used both ways (the cells' assertions sample it); that one warning is waived for the
whole design when a vendored cell is present, and house rule S5 keeps a study's own
flops synchronous.

**Mixing reset styles.** Our units reset synchronously (`rst_n`, active low,
sampled on `clk`); the PULP cells reset asynchronously from `rst_ni`. An asynchronous
reset pin acts the moment its net moves, so it must never be driven by combinational
logic: `rst_ni = rst_n & ~soft_reset` glitches when its inputs change together and can
put a cell into reset between clock edges. Lint rule S15 checks it on the yosys netlist:
every asynchronous reset pin must be driven directly by a flop output or by a module
input that the header declares a registered reset (`Interfaces: ... [reset]` group,
`(registered)` in its note). The unit top provides that register once with
**`asp_rst_bridge`** (`clk`, `rst_n` in; `rst_ni` out: `rst_n` one cycle late through
one flop; data sheet `catalogue/asp_rst_bridge.json`, 1 FF) and connects every vendored
cell's `rst_ni` to its `rst_ni`; a soft reset is folded into the bridge's `rst_n` input
(logic before the flop is fine). The vendored `sync` was considered and not used: its own
flops reset asynchronously from an `rst_ni` of their own (the same problem one level
down, or a constant tie that leaves the output unknown for two cycles), and it carries
the CDC attributes `dont_touch`/`async_reg`, which do not belong on a same-clock reset.
PULP's `rstgen` is not vendored.

## Writing a module for the library

Only blocks two designs already wrote, lifted from the best copy, with module
parameters (never `params.svh` macros), a golden model, a cocotb bench at three parameter
points with random gaps and stalls (odd and non-power-of-two counts where legal), the
handshake properties in a property file `fv/<module>_props.sv` bound to the module and
proven with `asp prove --library <module>` (the stream checkers of `verify/props/`
assumed on inputs and asserted on outputs, plus conservation or an order check; the same
file runs as live assertions in every simulation; `docs/verification.md`), mutation testing of its bench (`python -m agentsparse.harness.lib.mutate_lib`,
`asp mutate`'s operators), and a data sheet.

A data sheet's mutation record names the files it measured with a digest of their
**bytes** (survivors name lines), and the measured files include the mutation engine
(`verify/mutate.py`), the bench helpers and the cell's own sources: **an edit to a comment
in any of them makes the record stale** (`tests/test_lib_catalogue.py` fails and names the
re-measure command, which needs only the simulation tools). Re-measure after such an
edit, or leave those files alone (2026-11-28: a sweep of comments made seven records
stale). `python -m agentsparse.harness.lib.mutate_rerun <cell> "<what changed>"`
re-measures the sheet's entry at its own point, size and seed and writes it only when the
counts and survivors are the same, keeping the hand-written fields (`argued`, `note`,
...) and adding the reason to `rerun`; a result that moved is not written and is measured
afresh with `--write` (its survivors read again).

## Harness RTL and the library

A harness copy was replaced by a library module only where the harness's own tests stay
green and Vivado out of context (xcu280, 300 MHz) shows no cost; the measurements are in
the commit messages.

| Harness copy | Library module | Outcome |
|---|---|---|
| `replay_reduce`'s chunk-sum tree | `asp_adder_tree` (R = all levels: one register, as before) | replaced; replay datapath 1,240 LUT / 590 FF and core 1,514 / 611 on `mul_exact`, WNS unchanged |
| `mc_first_set` (mem-ctrl) | `lzc` (MODE 0) | not replaced: `mc_sched` 1,390 -> 1,396 LUT, WNS 0.573 -> 0.540 ns; and the mem-ctrl lint test failed with the vendored cell inside |
| `mc_timer` (mem-ctrl) | `counter` (load, count down) | not replaced: `mc_chan` (six timers) 59 -> 71 LUT |
| `mc_pick_oldest` (mem-ctrl) | `rr_arb_tree` / `stream_arbiter` | not a match: with `ExtPrio` the tree grants the input at `rr_i` if it requests and otherwise "a random other active input" (its header); only the next priority uses the first-after-`rr_i` masks. Oldest-first is two trailing-zero counts, which is `mc_pick_oldest` over `mc_first_set` |
| skid bodies of `st_passthrough` / `st_starter`, the reset synchronisers of `mp_control` / `op_control`, the burst cuts of `mp_passthrough`, `mp_dup`, `mp_zip_issue`, `op_ds_fetch`, the MAC lanes of `op_ds_mac` / `tkm_mac` | `spill_register`, `sync`, `asp_burst_cut`, `asp_mac_lanes` | not changed then (recorded bitstreams); decided on 2026-11-23, below |

**2026-11-23.** Development bitstreams are not kept alive (decided 2026-11-22),
so the rows above were tried; same rule (harness tests green, Vivado OOC xcu280 300 MHz,
no more than a few percent of area, timing met). A rejected attempt is a commit and its
revert on the branch, with the numbers.

| Harness copy | Library module | Outcome (LUT / FF / WNS ns, before -> after) |
|---|---|---|
| `replay_reduce`'s tree | `asp_adder_tree` | replaced again (the 2026-11-22 swap restored); numbers above |
| `mp_passthrough`, `mp_dup` request cuts | `asp_burst_cut` (MAX_OUT 2, completion the cycle after issue: no limit added) | replaced: 194 / 130 / 1.025 -> 197 / 133 / 0.923 (mp_dup alike) |
| `op_ds_fetch` weight cut | `asp_burst_cut` (one command per frame) | not replaced: 278 / 121 / 1.200 -> 299 / 124 / 0.967 (+7.6 % LUT) and one request cycle lost per frame (a command is taken only once the previous one is cut) |
| `mp_zip_issue` per-stream cuts | S x `asp_burst_cut` | not replaced: 649 / 518 / 0.829 -> 825 / 506 / -0.676 (timing lost): the cut's length is combinational and here feeds the credit compare, the stream select and the round robin; the hand-written copy registers each stream's next length |
| `st_passthrough` / `st_starter` skid | `spill_register` | not replaced: at 32-bit words 107 / 171 / 2.545 -> 104 / 171 / 2.398, but at the example study's 256-bit words 706 / 1295 / 2.238 -> 964 / 1301 / 2.311 (+37 % LUT: the cell's output is a 2:1 mux of its two registers) |
| `op_ds_mac` lanes | `asp_mac_lanes` (DSP = 0) | replaced: 4533 / 3145 / 1.802 -> 4146 / 3665 / 1.262 (op_dense_small 4811 / 3299 / 1.150 -> 4652 / 3824 / 1.200); with DSP = 1: 2132 LUT / 3353 FF / 32 DSP / 0.889 (unit 2423 / 3507 / 32 / 0.889): DSP = 0 chosen for timing. The FF rise is the lanes' result register |
| `tkm_mac` | `asp_mac_lanes` | not a match: its accumulators are words of a block RAM (read, add, write back per beat), the lanes' are registers |
| `tkm_histogram`, `tkm_threshold` | `asp_histogram`, `asp_kth_scan` | replaced (the unit's copies deleted): tkm_front 1168 / 2066 / 1.852 -> 1195 / 2067 / 1.829; op_topk_matvec 4973 / 4613 / 1.317 -> 4998 / 4614 / 1.317 |
| `tkm_select`'s keep decision | `asp_tie_select` | not done: the cell is a stream stage with its own output register, `tkm_select` a buffer walker whose cycle model (`select_cycles`) the unit's tests check; inserting the stage moves every selection by a cycle and needs the walker to stall on the stage |
| `mp_control` / `op_control` reset synchronisers | `sync` (two stages, its reset tied off, as the hand-written stages had none) | replaced: identical numbers (1044 / 1057 / 2.011 and 1917 / 2150 / 2.136). Here `sync` does what it is for (ap_rst_n into the kernel); the rejection under "Mixing reset styles" is of `sync` as a same-clock bridge |

The cell reset the shells hand a unit (`rst_ni`, `harness/reset.py`) is the synchronizer's
output itself (or `op_soft_reset`'s register): a unit may connect it straight to a vendored
cell's `rst_ni`, declared in its header as `cell reset [level]: rst_ni (registered, active
low)` for S15; or bridge its own `rst_n` with `asp_rst_bridge` (one cycle later; the
shells' streams are idle on the first two edges after reset, checked in the operator
kernel simulation). `asp_rst_bridge` has a bound property file (proven) and a Vivado data
sheet entry.

The AXI-Lite register blocks `mp_csr` / `op_csr` stay as they are (they sit on working
bitstreams). Replacing one with `axi_lite_regs` would take: the AXI-Lite channels packed
into the PULP `req_lite_t`/`resp_lite_t` structs (the `axi/typedef.svh` macros) in the
wrapper; the register map re-expressed as bytes (`RegNumBytes`, a read-only mask
`AxiReadOnly` for status, counters and checksum, `reg_d_i`/`reg_load_i` to load them each
cycle); `start` and the side-table write port derived from `wr_active_o` of their bytes
(the cell has no write strobe per register, only per byte); `wstrb` then honoured (the
current blocks ignore it); the host's register offsets checked against the new map; and a
bitstream rebuild of each kernel, with the card runs the old ones answered.

## Registered stages in `asp_mac_lanes` (`PIPE`)

The engine study's lanes closed 300 MHz with a thin margin through a local wrapper
(`spa_mac`: the product registered in front of the cell). The cell now
has the option itself: `PIPE = 0` (default, unchanged: operands, multiply and add in one
cycle, latency 1), `PIPE = 1` (the product registered before the add, latency 2),
`PIPE = 2` (the operands registered too, latency 3). Each stage is an elastic register (it
takes a beat while the stage after it can; the ready path runs back through the stages in
the same cycle), so the throughput stays one beat per cycle. With a stage the output is the
accumulator itself, no result register: `out_acc` is the row's sum while `out_valid` is
high and the running sum while it is low (with `PIPE = 0` it holds the last sum).

Golden model: the same `mac_lanes` (a stage changes when a sum appears, never what it is)
and `latency(PIPE)`; the bench checks every lane under gaps and stalls and the latency at
full rate at four more points; the property file bounds the words outstanding by
`PIPE + 1` and the cycles a word may wait on an idle output by `PIPE`, proven at three more
points (`asp prove --library asp_mac_lanes`, five proven).

Cost, 40 lanes int8, `ACC_W` 32, `DSP = 1`, Vivado 2023.2 out of context at 300 MHz between
registers (`python -m agentsparse.harness.lib.measure asp_mac_lanes --set PIPE=P ...
--steps vivado,vivado_impl --wrap`; `vivado_impl` is the same `vivado_ooc.tcl` run through
place and route that `asp synth --impl` uses). LUT / DSP48E2 / WNS; synthesis, then routed:

| `PIPE` | before 2026-11-23 | this cell |
|---|---|---|
| 0 | 1,292 / 40 / +0.832 ns; routed 1,290 / 40 / +0.410 ns | 1,292 / 40 / +0.757 ns; routed 1,291 / 40 / +0.441 ns |
| 1 | 4 / 80 / +1.785 ns; routed 3 / 80 / +1.322 ns | 5 / 40 / +2.193 ns; routed 4 / 40 / +2.014 ns |
| 2 | 6 / 80 / +1.785 ns; routed 3 / 80 / +1.476 ns | 7 / 40 / +2.187 ns; routed 5 / 40 / +1.790 ns |

With a stage the cell now takes **one DSP48E2 per lane**: multiply, product register and
accumulator in one block (Vivado's report: `((C:0x0) or P)+(A*B)'`, the `first` beat
selecting 0 instead of P). `PIPE = 0` still maps the products to DSPs and the adds to LUTs.

How it was reached (2026-11-23, by inference; no DSP48E2 primitive, so the simulation, yosys
and ASAP7 paths read the same plain RTL as before). Until then the add was written
`(first ? '0 : acc) + ACC_W'(product)` on an unsigned accumulator, and Vivado mapped each
lane to a multiplier DSP `(A*B)'` feeding an accumulator DSP `((C:0x0) or P)+A:B`. Tried
at 8 lanes: `use_dsp` on the accumulator as well, a single clock enable for the whole
pipeline instead of the elastic stages, a signed accumulator with the cast kept: two DSPs
each time. The vendor's multiply-accumulate template (UG901 style: one clock enable,
signed registers, `adder_out <= old_result + mult_reg`) gave one DSP at 16 bits, and at 8
bits once `use_dsp` was set. What made the difference in the cell was the add itself: a
signed accumulator base (`acc_base = first ? '0 : acc`, a signed variable) plus the signed
product, widened (or, `ACC_W < AW + BW`, cut) by the language rather than by an explicit
cast. The elastic stages and the latency are unchanged. Two pitfalls on the way: the
conditional written inline (`(first ? '0 : acc) + product`) is unsigned because `'0` is,
so the product was zero-extended (wrong sums for negative products; the bench caught it
at every point with `ACC_W > AW + BW`; the proof did not, its properties are about the
handshake only); and Verilator warns on the implicit width change (`WIDTHEXPAND`,
`WIDTHTRUNC`), waived on that one line with the reason in the source.

The first beat after reset must carry `in_first`: the accumulators have no reset (a DSP's
P register), so the golden function now refuses a sum begun without it instead of
assuming a zero start the hardware does not have. The bench gained `reset_mid_row` (a
reset in the middle of a row, then the rows again) and a point with `ACC_W < AW + BW`.

Records: editing the cell changes its token digest, and every record whose run handed
`asp_mac_lanes.sv` to a tool goes package-stale: 2,581 of the engine study's 12,870 records
at its `main` b5d2cfe (none in the other open studies).

## Three fixed-point cells from fable5_llm

`fx_recip` (1/x), `fx_rsqrt` (1/sqrt x) and `fx_silu` (x sigmoid x) are copied unmodified
from fable5_llm (https://github.com/coreyhahn/fable5_llm, Corey Hahn, MIT), with the ROM
files they read and the LICENSE, pinned by the bare commit `5da450c` (the repository has
no tag: `vendor add-repo` without `--tag`). `fx_pkg.sv`, the package of rounding helpers
`fx_silu` imports, came with them. Nothing of the repository was run.

| Cell | Interface | Latency, rate | Error against the real function (measured) |
|---|---|---|---|
| `fx_recip` | `start` -> `done` pulses; `v` 48 bits, `p` 6 bits: 1/(v 2^-p) = r 2^-30 2^e | 22 cycles, one job per 22 | relative, every mantissa (2^30): [-1.864e-9, +9.31e-10]; any legal v: \|rel\| <= 1.87e-9 |
| `fx_rsqrt` | as `fx_recip` | 31 cycles, one per 31 | every mantissa (3 x 2^30): [-1.863e-9, +2.322e-9]; any legal v: \|rel\| <= 2.8e-9 |
| `fx_silu` | `in_valid`/`in_x` (Q12, 21 bits) -> `out_valid`/`out_y` (Q12, 16 bits), no ready | 7 cycles, one per cycle | every input (2^21): \|x\| < 8: <= 1.90 LSB (4.6e-4); **saturates at 7.99976 from x = 8.0024** |

Cost, Vivado 2023.2 out of context on the xcu280 at 300 MHz (`measure --steps
vivado,vivado_impl`, the cell in its flat fixture; LUT / FF / DSP48E2 / BRAM tiles / WNS,
synthesis then routed): `fx_recip` 467 / 181 / 4 / 0.5 / +1.082 ns, routed 435 LUT,
+0.641 ns; `fx_rsqrt` 452 / 185 / 4 / 0.5 / +1.103 ns, routed 434 LUT, +0.587 ns;
`fx_silu` 174 / 93 / 3 / 0.5 / +0.813 ns, routed 174 LUT, +0.429 ns; `asp_fx_stream`
(synthesis) 471 / 183 (recip) and 452 / 187 (rsqrt), the unit's numbers plus the two flags.

Our side: golden models written from each cell's arithmetic definition
(`model/fable5_fx.py`; its seed and sigmoid tables, computed with exact arithmetic, equal
the ROM files word for word), the error sweeps (`python -m
agentsparse.harness.lib.model.fable5_fx_error`, about two minutes for every mantissa),
cocotb benches through flat fixtures (`tb/third_party/test_fx_*.py`: every ROM segment's
ends, powers of two over 48 bits, every `p`, 1,500 random inputs in the merge tier and
50,000 nightly; for SiLU every input of the table range in the merge tier and all 2^21
nightly), and the data sheets (`catalogue/fx_*.json`) with what the benches found:

- a `start` while `fx_recip`/`fx_rsqrt` is busy is dropped silently, and `v = 0` gives an
  undefined result at the usual latency; **`asp_fx_stream`** (ours) puts a valid/ready
  face on either unit (`RSQRT`), never drops an input and holds the result until taken
  (the unit's own result registers hold it: no payload register), 23 or 32 cycles, proven
  with `asp prove --library asp_fx_stream`;
- `fx_silu`'s valid pipeline has no reset (`rstn` is unused): its outputs are undefined
  for 7 cycles after power-up; it has no ready, so a stream consumer needs a FIFO of 8
  and a credit count in front;
- the cells read their ROM with `$readmemh(ROM_FILE)`, whose default is a bare file name.
  Every flow needs the absolute path: a data sheet, property file (`// prove:`) or
  `measure --set` writes `ROM_FILE=lib:third_party/fable5_llm/rtl/roms/<file>`, which
  `lib.param_value` turns into this installation's path (so no host path is written
  down). A study passes the path from its own parameters; kernel packaging does not yet
  copy `.hex` files into the IP (not tried).

Llama-3.1-8B-Instruct ranges (one probe, 8,239 teacher-forced tokens of wikitext-2 and a
chat prompt, bf16, hooks on every norm and gate projection; run outside this repository):
the RMSNorm inputs'
mean square spans 2.3e-7 to 70 (eps 1e-5 is added by the caller: the cell has no epsilon
input), max |x| 324 at the BOS token and one other; the cells' relative error is about
1e-9 everywhere in that range. The SiLU inputs (gate projections) span -28.0 to +23.4,
and values above the rail occur in 17 of the 32 layers: a few per 8,000 tokens in layers
1, 15 to 17 and 19 to 28 (up to 11.25, so errors up to 3.2), 64 values in layer 29, 777 in layer 30
and 886,785 in layer 31 (0.75 % of its values; 94 % of its tokens have at least one), all
returned as 7.99976 (errors up to 15.4). In all, 2.4e-4 of the gate values outside BOS.
So `fx_silu` as it is does not fit Llama-3.1-8B: the rail needs moving (a wider output, or
the gate product formed before the clip), above all for the last layers. The input never
comes near the 21-bit limit (|x| < 256).

## A SiLU for the whole gate range: `asp_silu`

`fx_silu` saturates at +7.99976, and a Llama-3.1-8B gate input goes to +23.4 (above). Ours,
`asp_silu`, keeps `fx_silu`'s method (the 256-segment piecewise-linear Q15 sigmoid over
[-16, 16), the same index, interpolation and rounding) and changes two things: the knots
are not capped below 1.0 (17 bits, the top ones exactly 32768, so `silu(x) = x` for
`x >= 16`) and the output is 21 bits Q12, as wide as the input, so nothing saturates
(`|silu(x)| <= |x|` for `x > 0`, `silu(x) >= -0.28`). The gate product `silu(g) * u` stays
outside: `u` arrives in the linear layer's format, the datapath's choice, and one job per
module. `fx_silu` stays vendored unchanged; below `x = 8` the two give the same integers.

| | `fx_silu` (vendored) | `asp_silu` (ours) |
|---|---|---|
| output | Q12, 16 bits, clipped at 7.99976 | Q12, 21 bits, no clip |
| error over all 2^21 inputs | 1.90 LSB for \|x\| < 8; up to 248 (x - 8) above the rail | **1.90 LSB everywhere** (mean 0.023); stated bound 2.5 LSB holds at every input |
| handshake | valid only, no ready, valid registers not reset | valid/ready, whole-pipeline stall, valid bits reset |
| latency | 7 cycles | 5 cycles |
| table | `$readmemh` of a ROM file (an absolute path through every flow) | a constant in the RTL through `asp_rom` (written and checked by `model/asp_silu.py`) |

Checked: the bench feeds every input of [-16.25, 16.25), every 7th of the measured gate
range, the ends and 2,000 random inputs under random gaps and stalls in the merge tier, all
2^21 inputs nightly; `asp prove --library asp_silu` proves the stream contracts, order and
count, and the exact latency at full rate (abc pdr, 110 s). Cost, Vivado 2023.2 out of
context on the xcu280 at 300 MHz: 557 LUT / 103 FF / 2 DSP48E2 / no BRAM, WNS +1.099 ns;
routed 553 LUT, +0.693 ns (the 256 x 34-bit table lands in LUTs, where `fx_silu`'s
`$readmemh` ROM takes half a BRAM tile and 174 LUT).
