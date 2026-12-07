# Netlist emulation: a cell of any width, at model scale, from its gates

A study brings an arithmetic cell as RTL (`y = cell(a, b)`). The fixed-point path
(`docs/CLI.md`, `docs/STREAMING.md`) already evaluates an 8x8 cell bit-exactly on a whole
model by tabulating its twin. Wider cells have no table: 16x16 is 2^32 pairs. This page
covers the path that evaluates such a cell from its **synthesized gate netlist**, with no
emulation code written by the researcher, checked against the RTL before any model run.

Code: `torch_model_injector/netlist.py` (reader, evaluators, mode choice, manifest),
`netlist_cuda.py` (the generated CUDA kernel), `emu_cli.py` (`tmi emu`). The hardware side
(`asp replay emu`, `agentsparse/harness/cells/emu.py`) synthesizes the netlist, runs the
equivalence check and writes the manifest; its page is `docs/emulation.md` there.

## What it does

1. **Reads** a flattened yosys JSON netlist of generic gates (`$_AND_`, `$_OR_`, `$_XOR_`,
   `$_MUX_`, their inverted forms, AOI/OAI, and flip-flops). Ports are the cell contract's:
   `a`, `b`, `y`, and for a pipelined cell `clk`, `rst_n`, `in_valid`, `out_valid`.
2. **Checks it is stateless.** `rst_n` and `in_valid` are held at 1 (streaming, out of
   reset). A flip-flop becomes a wire only when its reset is then inactive and its enable
   active; it is refused otherwise. A loop through a register, a gate combining values of
   different register depths, or output bits of different depths are state, and are refused
   with the reason. The registers on every path to `y` must equal the sidecar's latency.
3. **Simplifies** the gate list: constant propagation, double negation, structural hashing,
   dead logic removed, nodes renumbered in topological order. The result, and every kernel
   generated from it, is a deterministic function of the netlist.
4. **Evaluates it bit-sliced.** One machine word carries one wire for 32 (CUDA) or 64
   (NumPy, torch) products, so one pass over the gate list computes 32 or 64 products. The
   cell path accumulates exactly, so the products of a dot product may be summed in any
   order. They are sliced along the reduction index and summed by popcount:
   `sum_j y_j = sum_k ±2^k · popcount(word of output bit k)`, with the sign bit weighted
   negative for a signed cell.

## The three modes

`--cell-mode` (default `auto`):

| Mode | When `auto` picks it | How |
|---|---|---|
| `table` | both quantized operands have at most 8 bits | the existing table path (the twin tabulated, exact int8 matmul plus indicator matmuls) |
| `correction` | the generator proves `cell(a, b) = a*b + E[bits of a, bits of b]` with `E` over at most 16 operand bits | the exact integer matmul plus, per key value of the activations, one int8 indicator matmul against the gathered `E` rows (`intkernels.key_table_matmul`) |
| `bitslice` | otherwise | the gate list, 32 products per word (generated CUDA kernel) or 64 (torch fallback) |

How `correction` is proved (`netlist.find_correction`): every operand bit is flipped on the
check vectors to find which bits `y - a*b` depends on. If at most 16 bits remain, `E` is
tabulated over them and the form is checked on every pair (operands of at most 20 bits) or
on every corner pair plus 2^16 random pairs (recorded as not exhaustive). The mandatory
equivalence check (below) then runs the correction path too. A lower-OR or truncated
Baugh-Wooley multiplier at `K` low columns collapses to `2K` bits. A sign-magnitude cell
does not collapse: its sign bit flips everything. The compressor-tree cell does not either,
because its error depends on every low-column bit.

`gather` and `direct` are unchanged. `--cell-mode correction` on a cell whose form cannot
be proved is refused.

## Using it

```bash
# the hardware side writes and checks the manifest (yosys, Verilator, then tmi emu check)
asp replay emu --cell hw/rtl/my_cell.toml --set K=6          # -> build/emu/my_cell_K6.emu.json

# the injector takes it; refused unless its equivalence check passed for this netlist
tmi eval -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -t wikitext --limit 4 \
  --spec '{"policy": "identity", "include": ["*mlp.down_proj"]}' --spec spec_int16.json \
  --cell-netlist build/emu/my_cell_K6.emu.json [--cell-mode bitslice] [--cell-emu torch]

tmi emu info build/emu/my_cell_K6.emu.json     # gates, the mode for wide operands and why
```

`asp replay eval` does both steps itself when the operands are wider than 8 bits or a
netlist mode is named.

- **The manifest** (`<cell>.emu.json`, format 1) names the netlist file and its sha256, the
  cell (`cell`, `twin`, `params`), `widths`, `signed`, `latency` and `accumulate`, plus
  `equivalence`: `ok`, `record` (the id of the check's `function` record), `vectors`,
  `exhaustive`, and the netlist digest the check ran on.
- **What the injector checks before it starts.** The netlist's sha256 matches the manifest,
  `accumulate` is `exact`, and the twin and parameters equal the shared specification's
  cell. The check passed (`equivalence.ok`) on this netlist. Anything else stops the run
  before the model loads.
- **The check on every call** is unchanged: `--check-rows` rows are recomputed by the twin.
  A netlist that disagrees with its twin is caught on the first call even when the manifest
  says it passed (`tests/test_netlist.py::test_a_wrong_twin_is_caught_per_call`).
- **Records.** The result document's `injector.shared_spec.cell_netlist` and per-target
  `netlist` blocks hold the manifest, netlist sha256, gate count, equivalence record,
  backend, nvcc version and source hash. Its `record` block gets `tools.cell_mode`,
  `tools.cell_netlist`, the manifest path and `record:<equivalence id>` in `artifacts`.
- **The CUDA kernel** is built with the system `nvcc` (`$TMI_NVCC`, `$CUDA_HOME`,
  `/usr/local/cuda`, `PATH`) as a shared library with `extern "C"` entry points. It is
  called through ctypes on torch's current stream, with no `torch.utils.cpp_extension` and
  no host compiler matching torch's headers. Libraries are cached by source hash, nvcc
  version and architecture in `$TMI_EMU_CACHE` (default
  `~/.cache/torch_model_injector/emu`). `--cell-emu torch` forces the pure-torch fallback
  (also used without a GPU or nvcc): the same gate list on int64 words, with a byte-table
  popcount. It is slow, but it needs nothing beyond torch.

## Cost per multiply

Per 32 products the kernel executes the gate list once, then one `POPC` and a shift-add per
output bit. nvcc folds two- and three-input gates and inversions into `LOP3`: the SASS of
the generated kernels has 0.67 to 0.70 `LOP3` per gate. That is about 5.6 `LOP3` per multiply
for a 267-gate 8x8 cell and 28.6 for the 1,316-gate 16x16 compressor cell. The cost per
multiply is therefore about `0.7 · gates / 32` logic instructions, plus `w_y / 32` popcounts
and a fixed overhead of about 12 instructions (IMAD, LEA, shifts) per 32 products.

Measured on the RTX A6000 at the W0 layer shape (5632 -> 2048, median of at least 5 runs,
CUDA events), 2026-11-20. The GPU was shared with other evaluation jobs, so every row is
labelled:

- **idle:** no other compute process.
- **contended 1:** three Llama-3.2-3B evaluations, 100 % utilisation.
- **contended 2:** five other processes, 93 to 98 % utilisation.

| Cell | Mode | Gates | F = 2048 | F = 8192 | GPU |
|---|---|---:|---:|---:|---|
| approx-mul `mul_or_bw` K = 6 (8x8) | bitslice | 267 | 1,288 | – | idle |
| same | bitslice | 267 | 319 | 283 | contended 1 |
| same | bitslice | 267 | 951 | 967 | contended 2 |
| approx-mul `mul_or_sm` K = 6 (8x8) | bitslice | 301 | 828 | 834 | contended 2 |
| probe cell C, 16x16 compressor tree, PM | bitslice | 1,316 | 57 | 63 | contended 1 |
| same | bitslice | 1,316 | 219 | 223 | contended 2 |
| 16x16 lower-OR Baugh-Wooley, K = 6 | bitslice | 1,416 | 59 | 63 | contended 1 |
| same | bitslice | 1,416 | 216 | 204 | contended 2 |
| same | correction (`auto`) | – | 262 | – | contended 2 |

All rates are in GMAC/s. The correction row: 6.6 ms for the exact part (`int16_matmul`,
four int8 tensor-core matmuls) and 84 ms for the 64 indicator matmuls of the 12-bit table.
"Probe cell C" is a 16x16 approximate multiplier from an earlier experiment of ours that
came with its own CUDA kernel, written for that cell; that kernel ran at 313 to 334 GMAC/s idle and
95 to 102 contended.

**Why the generated kernel for cell C is slower.** The probe's kernel uses the error
identity `AM = a*b + Vfinal - V0`: it evaluates only the 136 low-region partial-product
bits and their compressors, and takes `sum a*b` from tensor cores. The generator gets the
whole synthesized netlist, upper exact half and final adder included (1,316 gates), and
finds no correction form, because the error depends on all 32 operand bits. Under similar
contention (contended 1, against the probe's contended runs) it is about 0.6x the
cell-specific kernel.

## Checked so far (2026-11-20)

All runs: TinyLlama-1.1B, every `mlp.down_proj`, wikitext `--limit 2`, context 2048.

- **The approx-mul cells, table path against netlist path.** Both forms of the study's
  lower-OR cell (`mul_or_bw_kc`, `mul_or_sm_kc`) were run at the study's 16 points, K = 0,
  2, 4, 6, 8 without correction and K = 4, 6, 8 with it, at int8, through
  `--cell-mode table` and `--cell-mode bitslice`. All 16 perplexities are equal to every
  printed digit; for example `mul_or_sm_kc` K = 6 gives 17.5046348303577 both ways. Each
  netlist was checked on all 65,536 pairs against the twin and the RTL first. Under
  contention, a down_proj call took about 0.04 s in bitslice and up to 2.8 s in the table
  path for the cells with many error rows.
- **W16A16:**
  - probe cell C (PM) as RTL: checked on 1,056,497 pairs (corners + 2^20
    random), bit-exact; perplexity 1,619.6;
  - the 16x16 lower-OR cell at K = 6, in correction mode: perplexity 17.2695;
  - the exact int16 design: 17.2655.

  Under the probe's signed reading, cell C is strongly negatively biased (mean error about
  -17,000 per product), and on every layer that destroys the model.
- **A planted RTL/twin mismatch** (one compressor's carry function swapped in the RTL
  only) gave 2,942 mismatches over 1,056,497 pairs. The check failed, and `asp replay eval`
  refused the model run.

## Limits (version 1)

- **Stateless cells only.** Combinational cells, or feed-forward pipelines whose registers
  are all enabled while streaming. Cells that carry state from product to product (error
  feedback, a running sum inside the cell) are refused.
- **Declared accumulation: `exact` only.** The cell path sums exactly. `saturating` is
  refused: its result depends on the order of the adds, so a popcount over 32 products is
  not legal. Model it as a unit golden model (`unit_model`) with the cell inside. `fused`
  is refused as stateful. Nothing is approximated.
- **Two operands, one result.** Ports `a`, `b`, `y`. A cell with a third input (a per-lane
  mode, a carry in) needs the contract widened.
- **Signedness** is the manifest's, the same for both operands and the result.
- **Not in `tmi capture`.** Captures of a wide cell still use `direct`.
- **Sampled, not proved,** above 20 operand bits. The check covers every corner pair plus
  2^20 random pairs by default (`asp replay emu --samples`). A mismatch that hits fewer
  pairs can escape it; the per-call twin check is the second net.

## Prior art

| Tool | What it gives a study | What it does not |
|---|---|---|
| TFApprox (DATE 2020; `ehw-fit/tf-approximate`) | TensorFlow approximate convolution layers on the GPU. The multiplier is a truth table in CUDA texture memory, typically 8x8, for example from EvoApproxLib | table only, so no wide operands; no netlist input; TensorFlow 1.x era |
| AdaPT (2022; `dimdano/adapt`) | PyTorch approximate inference and approximation-aware retraining. Lookup tables run on the CPU with OpenMP and vector instructions | the public code supports 8-bit signed multipliers (256x256 headers) |
| ApproxTrain (TCAD 2023; `AaronJing/ApproxTrain`) | TensorFlow GPU training and inference with approximate floating-point multipliers. A C/C++ multiplier model is converted into a mantissa lookup table | tables up to an 11-bit mantissa; beyond that its README points to "direct C simulation" |
| TorchApprox (2023; `etrommer/torch-approx`) | PyTorch approximate multiplication with throughput models that replace the array lookup; quantization-aware | behavioural or table models of narrow multipliers, not gate-level |
| GPU gate-level simulators (for example GATSPI) | many cycles of a large netlist, for verification and power | not a model-scale dot-product evaluation |

What is new here is generating the evaluation from the cell's own synthesized netlist, for
operands of any width. The table, correction and bit-slice choice is made per netlist, and
a mandatory, recorded equivalence check runs against the RTL and the twin before any model
run. For an 8x8 cell, the existing tools and the injector's own table path give the same
thing.
