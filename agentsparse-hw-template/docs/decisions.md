# Design decisions of the template

The decisions that explain the template as it is now: what was chosen, what was measured
or ruled out, and why. This file is template-only (`asp new` drops `docs/`); a study keeps
its own decisions in its `decisions.md`. Earlier flavors and layouts of the template are
not part of this release; where an entry needs that history it says only what was learned.

## 2026-09-02: generated parameters are `` `define`` macros, not a SystemVerilog package

A generated package (`localparam`s imported with `import params_pkg::*`) parsed in
Verilator 5 but not in yosys's built-in Verilog frontend (`syntax error, unexpected
TOK_IMPORT`), which broke the open synthesis estimate. Rather than require an sv2v or
slang preprocessing step on every machine, `asp regress --regen` writes
`hw/rtl/gen/params.svh` with `` `define``s, read through `` `include "params.svh"`` and an
include directory. Less idiomatic SystemVerilog, but it parses in Verilator, yosys and the
vendor tools, and the same header serves the FPGA and ASIC flows. `model/config.py` stays
the only place a parameter is defined; the header is generated and never edited.

## 2026-09-04: synchronous reset only

With an asynchronous active-low reset the cocotb suites, yosys `synth_xilinx` and Vivado
passed unchanged (same LUT and FF counts, same WNS), but mapping to the ASAP7 library
failed: `dffs with async set or reset are not supported`. With a synchronous reset the same
unit mapped and timed. Vitis HLS makes kernels with AXI ports synchronous active-low
whatever it is asked (`Reset is fixed to synchronous and active low`), so HLS-generated RTL
agrees. The template therefore uses a synchronous `rst_n` only, and the reset-style knob
of the earlier template was removed (hardware-style contract, rule S5).

## 2026-11-20: the template is the thin study skeleton of contract `study.md`

Copies of the regression driver, report parsers, Tcl and HLS compatibility header in every
study drifted apart and fixes never flowed back. All of that lives in the `agentsparse`
package and is called by path; `asp new` copies only what a study owns (the layout of
`study.md`: `study.toml`, the four documents, `model/`, `hw/`, `tb/<module>/`).
`template.toml` says what is template-only and what belongs to each flavor.

Two flavors: `rtl` (the core path) and `hls` (experimental). Earlier flavors and the
architecture-slot ("seam") check are not part of this release; `agentsparse/docs/archived.md`
says what was learned from them.

## 2026-11-20: the rtl worked example is four modules, one job each

`abs_mag` (combinational magnitude), `keep_filter` (one registered ready/valid stage),
`kept_counter` (observes the output stream) and `sparsify_unit` (wiring only). One golden
function and one cocotb testbench per module, so the golden mirror, the per-module
testbench and the walkthrough section per module are visible in the smallest example that
has them. It is what a study copies and then replaces module by module.

## 2026-11-23: the hls worked example is the rtl unit in C++, behind a hand-written wrapper

The hls example implements the same stream unit: stage functions in
`hw/hls/sparsify_stages.h`, a top with interface pragmas only (free-running
`ap_ctrl_none`, `axis` streams with register slices, plain-wire scalars), tuning in
`hw/hls/directives.tcl`. The hand-written wrapper `hw/rtl/sparsify_hls.sv` gives the
generated RTL the rtl example's port names, so the rtl steps (cocotb testbench, `asp prove`,
`asp gls`, Vivado, ASAP7) run on the generated RTL unchanged. `directives.tcl` sets
`hls_reset all`: the count output reads a pipeline register, which otherwise starts random.

Known gap: the example does not pass Vitis co-simulation. The free-running top still holds
its last output word when the simulation ends, so Vitis' C post-check sees one word fewer
than the C side wrote and fails; `study.toml` therefore leaves `[cosim]` commented out
(`docs/synthesis.md`, "hls flavor: csynth and cosim").

Measured on an earlier, memory-mapped (`m_axi`) version of the example, and still the rule
for an hls unit with memory ports: one `m_axi` bundle shared by the input and the outputs
cost II=2 (reads and writes serialised); a scalar placed on the bundle of a streamed array
cost that array its burst. One bundle per array, and scalars on a bundle of their own.
