# Interface contract: approx-mul

Status: **approved** (2026-11-20, by the researcher, after the study was complete; until then it stood as approved-by-agent).

Written by the agent from `brief.md`.

Written for review: every decision the brief left open is listed in section 5 and marked
*provisional*.

## 1. Restatement

An 8x8 signed multiplier whose partial-product bits are generated exactly. Bit
`p = a_i AND b_j` sits in column `c = i + j` (weight `2^c`). Columns `c >= K` are summed
exactly with carries. Each column `c < K` is replaced by the OR of its bits: one output
bit, no carry out. A constant `C` is added when both operands are non-zero. `K = 0` is
the exact multiplier.

Worked example (sign-magnitude form, `K = 4`, `C = 0`): `a = 7`, `b = 3`. Rows of the
unsigned array: row 0 = `0111` (b0 = 1), row 1 = `0111` shifted by 1 = `1110`. Column
counts: c0: 1, c1: 2, c2: 2, c3: 1. Exact: `1 + 2*2 + 2*4 + 1*8 = 21`. OR: c0..c3 =
`1,1,1,1` = 15, and nothing is left in columns >= 4, so `y = 15`. Error -6.

Worked example (Baugh-Wooley form, `K = 6`, `C = 0`): `a = b = -1`. The low seven bits of
each operand are all ones, so column `c < 6` holds `c + 1` ones and loses `c * 2^c`:
`0 + 2 + 8 + 24 + 64 + 160 = 258`. `y = 1 - 258 = -257`.

## 2. Interface

Cell contract of the replay harness (`harness.md`, "replay"), combinational form:

```
module <cell> #(parameter int W = 8, localparam int OUT_W = 2*W)
  (input logic [W-1:0] a, b, output logic [OUT_W-1:0] y);   // two's complement, no handshake
```

Harness: `replay` (the brief's landing spot is the multipliers of an int8
multiply-accumulate array, which is what the replay core is: `LANES = 16` cells, exact
32-bit accumulation, one 16-element chunk per cycle). The real landing spot's array would
feed the cells from a weight-stationary or output-stationary dataflow; the replay core
streams one activation row against M weight rows, which changes nothing about a
combinational cell's function or cost.

## 3. Data formats

`a` = activation, `b` = weight, both int8 two's complement (symmetric quantization, range
-127..127 from the injector; the cells also accept -128). `y` = int16 two's complement.
Quantization: per-row absmax for both (one scale per token, one per output row), as in
`spec.json`.

## 4. Parameters

| Name | Values | Where |
|---|---|---|
| `W` | 8 | `model/config.py` |
| `K` | 0, 2, 4, 6, 8 (brief: 2, 4, 6, 8; 0 as the structural exact point) | `config.py`, `or_cells.K_SWEEP` |
| `CORR` | 0, 1 | `config.py` |
| `C_BW`, `C_SM` | derived from `K` (`approx_mul.correction`): 0, 0, 3, 33, 349 (bw) and 0, 0, 3, 33, 178 (sm) at K = 0, 2, 4, 6, 8 | `config.py` |
| form | `bw`, `sm` | two modules |

Nothing is shared with a policy: the injector's "policy" is `identity` and the cell is
named by the shared specification's `arithmetic.cell` (one per variant, `cells/gen/specs/`).

## 5. Assumptions invented

- **A1 (provisional) Two sign forms.** The brief does not say how signed partial products
  are formed. Both ordinary forms are built and compared: two's complement Baugh-Wooley
  (`mul_or_bw`, the same array as the library's `mul_trunc6`) and sign-magnitude
  (`mul_or_sm`: magnitudes, unsigned 8x8 array, conditional negation).
- **A2 (provisional) Correction constant.** `C` = the rounded mean shortfall of the
  uncorrected cell over all uniform operand pairs with both operands non-zero: of the
  value for `bw`, of the magnitude for `sm` (whose signed mean error is zero by
  symmetry). Calibrated on uniform operands, as the classical constant-correction
  truncated multipliers are; it is not tuned on the workload. At `K = 2` it rounds to 0 for
  both forms, so the corrected `K = 2` cell is the uncorrected one and is not built.
- **A3 (provisional) Correction gating.** `C` is added only when both operands are
  non-zero (two 8-input ORs and an AND), so a zero operand still gives exactly zero. One
  in six to one in four captured activations is zero; an ungated constant would add `C`
  for each of them.
- **A4 (provisional) Where C enters.** `C` is added in the final adder with the OR-ed low
  bits, so it may carry into column `K`; with `C = 0` that addition is carry-free.
- **A5 (provisional) Real-operand error.** Besides the exhaustive uniform metrics, error
  is measured on operand pairs drawn from the captures (layers 1, 10, 20 of `down_proj`),
  and as dot-product error on full 5,632-element rows, because the uniform metrics hide
  how the error behaves on the small activations the model actually produces.

## 6. Correctness definition

Bit-exact: every cell's RTL equals its twin on all 65,536 operand pairs (`asp replay run`,
`function` / `sim_rtl`), the reviewed modules equal their golden functions on all pairs at
the regression point (`asp regress`), and the replay core with each cell equals the golden
core built from the twin on the captured vectors. Accuracy: the injector's fixed-point path
with the twin (`accuracy` / `eval`); the exact int8 design is the reference. No selection,
so no tie rule; no agreement script (nothing is selected; the policy is `identity`).

## 7. Module plan

| Module | Golden function | Role |
|---|---|---|
| `mul_or_bw` | `model/approx_mul.py::mul_or_bw` | reviewed source of the Baugh-Wooley cells |
| `mul_or_sm` | `model/approx_mul.py::mul_or_sm` | reviewed source of the sign-magnitude cells |
| `cells/gen/mul_or_<form>_k<K>[c]` | `model/or_cells.py::<same name>` | generated copies, one per variant (the cell- and core-scope cost records come from these) |
| `cells/param/mul_or_<form>_kc` | `cells/param/or_kc.py::mul_or_<form>_kc` | the same modules with `K` and `CORR` as module parameters (harness.md 0.3); the accuracy path and the datapath-scope costs since the restudy |

The 16-lane core is the harness's (`replay_ctrl`, `replay_lanes`, `replay_reduce`,
`replay_core`), not the study's.

## 8. Evidence plan

- Q1: function at `model` (`error_rate`, `med`, `mred`, `wce`, `bias`). Exhaustive over
  65,536 pairs for every variant (`asp replay` characterisation); real-operand error and
  dot-product SQNR from the captures (study script, `model` tier). Expected: uniform `med`
  near 0.125, 3.3, 33 for K of 2, 4 and 6 for both forms (computed by hand for K of 2:
  2/16). Points: K = 2, 4, 6, 8.
- Q2: cost at `route_asic` and `route_fpga` (`area_um2`, `lut`, `wns_ns`; revised in the
  restudy, the routed tiers are the answer) and at `synth_fpga` and `synth_asic`, cell alone,
  datapath and 16-lane core, every variant against `mul_exact` (`asp replay` cost steps); `route_fpga`
  (Vivado out-of-context place and route) and `route_asic` (ASAP7 post-route) for the exact
  baseline and the variants that survive question 3. Expected: the OR columns remove at most the
  adders of the low K columns, of the order of K(K-1)/2 full-adder cells out of about 50,
  so a LUT saving of a few percent to about 30 % for K of 8, before the sign-magnitude
  negations are paid.
- Q3: accuracy at `eval` (`ppl`): every variant on layer 10 alone, then all 22 `down_proj`
  layers for the variants whose single-layer loss is small, at CORR = 0 (the corrected
  cells on layer 10). Reference: exact int8, word perplexity 14.83 (14.87 before the
  float32 re-scoring).
- Q4: accuracy at `eval` (`ppl`) set against cost at `route_asic` (`area_um2`) for the
  same variants at CORR = 0, both against the exact design (`mul_exact` cell, exact int8 perplexity);
  the cost per scope: the cell between registers, the datapath (16 lanes and the
  reduction, no RAMs) and the core.
