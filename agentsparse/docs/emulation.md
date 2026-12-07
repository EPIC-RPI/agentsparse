# Netlist emulation: a study's cell at model scale, bit-exact to its RTL

A study brings an arithmetic cell in RTL under the cell contract (`docs/contracts/harness.md`,
"replay"), with its sidecar and NumPy twin. This page covers what lets the researcher get
model-scale accuracy at the arithmetic as built, without writing any emulation code:

```bash
asp replay emu --cell hw/rtl/my_cell.toml [--set K=6]        # netlist, manifest, check, record
asp replay eval --cell hw/rtl/my_cell.toml --spec spec_int16.json -m <model> --include '*down_proj'
```

`asp replay eval` runs the first step itself whenever the quantized operands are wider than
8 bits (no table is possible), or when `--cell-mode correction` or `--cell-mode bitslice`
is given. The code is `agentsparse/harness/cells/emu.py`. The evaluator and kernel
generator are in the injector (`torch_model_injector/netlist.py`, `netlist_cuda.py`;
`docs/NETLIST_EMULATION.md` there).

## What it does

1. **Netlist.** yosys flattens the cell's RTL at its parameter point and maps it to generic
   gates (`synth -flatten`, then `abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX`). The
   output is written as JSON to `build/emu/<cell>_<point>.gates.json`.
2. **Manifest** `build/emu/<cell>_<point>.emu.json`. It names the netlist and its sha256,
   the cell's widths, signedness, latency, twin and parameters, and the declared
   accumulation. It also records the sources' digest, so a changed RTL, header, sidecar or
   point regenerates it.
3. **Equivalence**, mandatory before any model-scale run. The injector's generated
   evaluations (`tmi emu check`: the NumPy word evaluator, the torch fallback, the CUDA
   kernel, and the correction form when proved) are compared with two references:
   - the cell's NumPy twin;
   - Verilator simulation of the RTL (a generated vector testbench; a pipelined cell gets
     one pair per cycle, read on `out_valid`).

   The vectors are every pair when the operands have at most 20 bits. Above that, they are
   every pair of corner values (0, ±1, the extremes, each power of two and its neighbours,
   alternating patterns) plus `--samples` uniform random pairs (default 2^20). The
   accumulation kernels are also run on a random layer against sums of per-product outputs.
4. **Record.** One `function` record at tier `sim_gate` (a simulation of the synthesized
   netlist).
   - Metrics: `bit_exact`, `vectors`, `gates`, and `mismatches_<path>_vs_<twin|rtl>` plus
     `mismatches_twin_vs_rtl`.
   - Tools: `yosys`, `verilator`, `nvcc`, `emu_paths`, `cell_mode` (the mode for wide
     operands), `cell_netlist` (the sha256).
   - Its id and verdict go into the manifest's `equivalence`.
   - The injector refuses a manifest without a passing check of that netlist, so **a failed
     check stops the run**. `asp replay eval` does not even start the injector for that
     cell.
5. **Accuracy records** of a netlist run carry the mode (`tools.cell_mode`), the netlist
   (`tools.cell_netlist`), the manifest, and `record:<id>` of the equivalence check in
   `artifacts`.

## The three modes

| Mode | When (`--cell-mode auto`) | Cost |
|---|---|---|
| `table` | quantized operands of at most 8 bits | the injector's table path, unchanged |
| `correction` | the cell is proved to be `a*b + E[bits]`, with `E` over at most 16 operand bits (for example a lower-OR or truncated array: `2K` bits) | one exact integer matmul plus one int8 indicator matmul per occurring key value |
| `bitslice` | otherwise (for example a compressor tree, a sign-magnitude cell) | about `gates / 32` logic instructions per multiply (32 products per word), plus one popcount per output bit per 32 products |

`--cell-mode` forces any of them; `--cell-mode correction` on an unprovable cell is refused.

## Declaring the accumulation

The sidecar may say `accumulate = "exact"`, which is also the default. The replay
contract's cell path accumulates exactly, and that is what makes summing 32 products by
popcount legal. `saturating` and `fused` are refused with the reason, never approximated. A
saturating accumulator belongs in a unit golden model (`asp replay eval --unit`). A fused
one is state from product to product.

## Limits (version 1)

- Stateless cells only: combinational, or a feed-forward pipeline whose registers are all
  enabled while streaming (`in_valid = 1`, out of reset). The injector refuses a feedback
  loop, a data-dependent enable, or mixed register depths.
- Exact accumulation only (above).
- Ports `a`, `b`, `y` only.
- Above 20 operand bits the check is sampled, and its count is recorded. Every model-run
  call still re-checks `--check-rows` rows against the twin.
- Speed is bounded by the gate count. A 16x16 multiplier of about 1,300 gates is about 4x
  slower per multiply than an 8x8 one of about 270 gates; see the measured rates in the
  injector's page.

## Prior art and what is new

Table-based emulators exist for narrow multipliers:

- **TFApprox:** TensorFlow, GPU texture-memory tables, 8x8.
- **AdaPT:** PyTorch, CPU tables; the public code takes 8-bit signed multipliers.
- **ApproxTrain:** TensorFlow GPU, floating-point multipliers with mantissa tables up to 11
  bits, direct C simulation above.
- **TorchApprox:** PyTorch throughput models of narrow multipliers.

GPU gate-level simulators (GATSPI and others) target verification and power, not
model-scale dot products. For an 8x8 cell any of these gives a study what the injector's
table path already gives.

What this adds: the evaluation is generated from the cell's own synthesized netlist,
operands can be of any width, and the mode is chosen per netlist. A recorded equivalence
check against the RTL and the twin gates every model run. The injector's page has the
comparison table.

## How a study uses it

1. Write the cell (RTL, sidecar, twin) as for the replay harness; `cells.check` passes.
2. `asp replay emu --cell <sidecar> [--grid ...]`: one check per point. Read the printed
   mode and gate count. A failure prints the first mismatching pairs (twin against RTL,
   path against RTL), and its record has `ok: false`.
3. `asp replay eval` as usual, with a shared specification whose `quant` has the operand
   widths the hardware uses (`int16` for a 16x16 cell). Result documents and records name
   the netlist and the check.
4. In `verdict.md`, quote the accuracy record together with the equivalence record it
   cites.
