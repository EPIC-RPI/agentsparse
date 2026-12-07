# Walkthrough: sparsify_hls (hls worked example)

One section per stage function and one for the top, headed by its name (contract
`hardware-style.md`, rule G4). The C++ in `hw/hls/sparsify_stages.h` is the reviewed
description; the RTL Vitis generates from it is verified, not reviewed: the C model
against the golden vectors (g++ and Vitis csim), then the generated RTL in its wrapper
`hw/rtl/sparsify_hls.sv` through the same steps as an rtl study (lint with the semantic
checks, the cocotb testbench with the protocol monitor, `asp prove`, `asp gls`, Vivado
out-of-context synthesis, ASAP7). Read it beside `model/sparsify.py`.

**Known gaps of this example** (the hls flavor is experimental): it needs Vitis HLS for
everything after the C model (without it, `asp regress --through sim_c` is as far as it
goes), and it does not pass Vitis' co-simulation, because the free-running top still holds
its last output word when the simulation ends; the template's synthesis guide
(docs/synthesis.md in the template repository) explains both.

The unit is the rtl flavor's stream unit (sparsify_unit) written in C++: a stream stage that zeroes
every element whose magnitude is below `threshold`, flags the survivors with `out_keep`,
and shows on `kept_count` how many it has kept since reset. Same ports, same golden
model.

```
sparsify_hls            hw/rtl/sparsify_hls.sv: port names, stream words cut to fields
└── sparsify_hls_gen_sparsify_hls   generated (build/<point>/hls/rtl/), from
    └── keep_filter                 hw/hls/sparsify_hls.cpp: interface pragmas, one call
        └── magnitude               inlined
```

## magnitude

**What.** The magnitude of one signed element. Golden: `magnitude`.

**Why this shape.** The result type `mag_t` is `MAG_W = DATA_W + 1` bits so the
magnitude of the most negative value fits; the negation is done in `wide_t`, one bit
wider than an element, so it is exact for every `DATA_W`. The C testbench checks it per
element against the reference file the vectors step writes (mag_ref.bin).

**Timing.** Combinational; inlined into `keep_filter`.

## keep_filter

**What.** One element per call: read it from `in_s`, compare its magnitude with the
threshold, write the element or zero with the keep flag in bit `DATA_W` of one output
word, add the flag to the static counter `kept` and write the counter to `kept_count`.
Golden: `sparsify_stream`.

**Why this shape.** A free-running unit (`mode=ap_ctrl_none port=return`): no start and
no done, so it is the same stream stage as the rtl flavor's unit and the same testbench
drives it. Data and keep
travel in one word because they share one handshake (two `hls::stream`s would be two
streams). The counter is a static variable: state that lives across calls.
`directives.tcl` sets `hls_reset all`: `kept_count` is the counter plus the keep flag
still in the pipeline register, and with only the control state reset that register
starts random, so the count would read 0 or 1 after reset until the first element.

**Timing.** `directives.tcl` pipelines the top at II=1: one element per cycle when the
output is not stalled. csynth reports the pipeline depth (its latency line); each stream
adds one AXI-stream register slice. The testbench's throughput test reports the cycles it
measured (cycles per element and latency in cycles, in the record of the simulation tier).

## sparsify_hls

**What.** The top: interface pragmas and one call (rule H4), and the hand-written wrapper
of the same name around the RTL Vitis generates for it. Golden: `sparsify_stream`.

**Why this shape.** Both streams are AXI-stream (`mode=axis`: valid/ready, the house
stream contract) with register slices on both sides (`register_mode=both`); `threshold`
and `kept_count` are plain wires (`mode=ap_none`). The flow has Vitis prefix every
generated module with the top's name and "_gen_", so the wrapper can carry the unit's
name; the wrapper maps `ap_clk -> clk`, `ap_rst_n -> rst_n` and
`<s>_TDATA / <s>_TVALID / <s>_TREADY -> <s>_data / <s>_valid / <s>_ready`, sign-extends
an element to its byte-padded data word and cuts the output word into `out_data` and
`out_keep`. `hw/fv/sparsify_hls_props.sv`
binds the stream checkers to the wrapper's ports: the generated RTL is proven to keep
the valid/ready contract at the unit boundary.

**Timing.** As `keep_filter`; the wrapper adds no logic.
