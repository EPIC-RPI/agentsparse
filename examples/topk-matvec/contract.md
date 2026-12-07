# Interface contract: topk-matvec

Status: **approved** (2026-11-20, by the researcher, after the study was complete; until then it stood as approved-by-agent).

Written for review: every invented decision is in section 5 and marked *provisional*. Supersedes the "ported, not yet reviewed" contract of the earlier insertion-list unit
(see decisions.md, "Architecture: magnitude histogram and threshold").

## 1. Restatement

For one activation vector x (N_IN signed 8-bit integers) and a weight matrix W
(N_OUT x N_IN, signed 8-bit), keep the K elements of x with the largest |x|, ties broken
towards the lower index, and compute y = W[:, sel] @ x[sel] exactly, reading only the K
selected weight columns.

The unit finds the selection without sorting: magnitudes are small integers
(0..2^(ACT_W-1)), so a histogram of the magnitudes gives the K-th largest magnitude T
directly, and a second pass over x keeps every element with |x| > T plus the first
`take` elements with |x| == T, in index order.

Worked example (N_IN = 8, K = 3): x = [2, -5, 0, 5, 1, -2, 5, 3].
Magnitudes 2 5 0 5 1 2 5 3; histogram: bin 5 = 3, bin 3 = 1, bin 2 = 2, bin 1 = 1,
bin 0 = 1. Scan from the top: bin 5 holds 3 >= K, so T = 5 and take = K - 0 = 3.
Second pass keeps indices 1, 3, 6 (all three 5s). With K = 4: bin 5 gives 3 < 4, bin 4
gives 3, bin 3 gives 4 >= 4, so T = 3, take = 4 - 3 = 1, kept: 1, 3, 6, 7.
With K = 5: T = 2 (cumulative 4 then 6), take = 1, kept: 0 (the lower-index 2), 1, 3, 6,
7; index 5 (also |x| = 2) is dropped by the tie rule.
y = W[:,0]*2 + W[:,1]*(-5) + W[:,3]*5 + W[:,6]*5 + W[:,7]*3 for K = 5.

## 2. Interface (top `topk_matvec`)

| Group | Signals | Handshake |
|---|---|---|
| clock, reset | `clk`, `rst_n` (synchronous, active low) | |
| control | `start` in, `busy` out, `done` out | `start` is a one-cycle pulse accepted when `busy` is low; `done` pulses once when `out_acc` holds the result |
| activation read port | `act_rd_en`, `act_rd_addr[IDX_W]` out, `act_rd_data[ACT_W]` in | synchronous RAM: data for the address of cycle t is on `act_rd_data` in cycle t+1; no handshake |
| weight column read port | `col_req`, `col_addr[IDX_W]` out, `col_data[N_OUT*W_W]` in | same synchronous-RAM timing; one column (all N_OUT rows) per word |
| result | `out_acc[N_OUT*ACC_W]` | held from `done` until the next `start` |
| counter | `cols_read[COUNT_W]` | weight columns read since reset |

Harness: **none** (the brief's landing spot, "a synchronous column RAM for now"). The
activation vector sits in a buffer the unit reads twice; in the landing spot that is the
buffer the previous layer (gate * up) writes into. Where the landing spot differs: real
weight memory has latency and a bandwidth below one N_OUT-byte column per cycle, so the
column port would need a request/response handshake. That is the memory-path harness
interface (`docs/contracts/harness.md`); whether the unit belongs there is answered in the
projection (Q4) and in decisions.md, not assumed.

## 3. Data formats

- Activations: ACT_W-bit two's complement, one per activation-RAM word, word j = x[j].
- Weights: column j of W is one word of the column RAM, row i in bits [i*W_W +: W_W].
- Accumulators: ACC_W-bit two's complement, lane i in `out_acc[i*ACC_W +: ACC_W]`.
- Quantization (shared with the policy, `spec.json`): int8 symmetric, per-row absmax for
  inputs (one scale per token vector) and weights (one per output row). The unit sees only
  the integers; scales are applied outside it.

## 4. Parameters (`model/config.py`)

| Name | Base | Sweep | Shared with policy |
|---|---|---|---|
| `N_IN` | 5632 | 64, 1024, 5632 | yes (`spec.json`) |
| `K` | 704 | 8 .. 1408 (704, 1056, 1408 at N_IN = 5632) | yes (`spec.json`, policy `k`) |
| `N_OUT` | 16 | fixed; the capture holds 64 rows | no (the policy has 2048) |
| `ACT_W`, `W_W` | 8, 8 | fixed | via `spec.json` quant (int8) |
| `DENSE` | 0 | 1 = baseline (requires K = N_IN) | no |
| derived | `MAX_MAG` = 2^(ACT_W-1), `N_BINS` = MAX_MAG + 1, `MAG_W` = ACT_W, `IDX_W` = bits(N_IN-1), `CNT_W` = bits(N_IN), `ACC_W` = ACT_W + W_W + bits(K), `COUNT_W` = 32 | | |

## 5. Assumptions invented (all *provisional*)

1. *Provisional:* selection architecture = magnitude histogram + threshold scan + filter
   pass (two passes over x). Candidates and expected costs are in section 9.
2. *Provisional:* the activation vector is read from a buffer outside the unit (synchronous
   RAM, read twice), not streamed in once. Its storage (N_IN bytes) is not counted in the
   unit's cost; the dossier states it.
3. *Provisional:* N_OUT = 16 lanes for cost. The MAC array is identical in the candidate and
   the dense baseline, so the selector's cost is the difference between the two.
4. *Provisional:* one selected column consumed per cycle (no backpressure on the column
   port). Valid for the synchronous column RAM of the brief, not for a memory with latency.
5. *Provisional:* the dense baseline is the same unit with the selector replaced by an
   index counter (`DENSE = 1`, K = N_IN): the same column port and MAC lanes, every column
   read once, no histogram pass. "The same unit at K = N_IN" with the selector still in
   would be charged a useless histogram pass.

## 6. Correctness definition

- **Selection:** the set of kept indices equals the K-element prefix of a stable sort by
  descending |x| (ties: the lower index is kept). This is the policy's `tie="low_index"`
  (`torch.sort(|x|, descending=True, stable=True)[:k]`); both sides implement it. The unit
  emits the kept indices in ascending order, which is the order of the policy's `selected`.
- **Bit-exact:** `out_acc` equals `model/topk_matvec.py::topk_matvec` lane by lane; the
  column addresses read equal the golden selection in order, exactly K of them; the cycle
  count from `start` to `done` equals `vector_cycles` of the golden model.
- **Agreement:** `model/check_agreement.py` compares the golden selection with the
  capture's `selected` and the golden output with `output_int` on every replayed vector
  (bridge contract 0.3). Capture taken with `tie="low_index"` so no tie-only mismatch is
  expected; any mismatch fails.

## 7. Module plan

| Module | Golden function | Role |
|---|---|---|
| `abs_mag` | `magnitude` | combinational |x| of one activation |
| `mag_histogram` | `histogram` | N_BINS counters, one per magnitude, cleared per vector |
| `threshold_scan` | `find_threshold` | walks the bins from MAX_MAG down, finds T and `take` |
| `select_filter` | `select_keep` | keeps |x| > T, and |x| == T while fewer than `take` were kept |
| `topk_select` | `topk_select` | pass 1 (histogram), scan, pass 2 (filter); emits selected (index, x) |
| `dense_select` | `dense_select` | baseline: emits every (index, x) in order |
| `mac_lanes` | `mac_columns` | N_OUT multiply-accumulate lanes, products registered |
| `topk_matvec` | `topk_matvec` | top: selector (or dense counter), column read, MAC lanes, done |

## 8. Evidence plan

- Q1: accuracy at `eval` (`ppl`, `density`), float and int8 (`spec.json` quant), K = 704,
  1056, 1408 against the dense model, TinyLlama wikitext `--limit 8`, `tie="low_index"`.
- Q2: cost at `route_fpga` (`lut`, `ff`, `wns_ns`) at 300 MHz over K at N_IN = 5632,
  candidate beside the dense baseline and beside the replaced insertion design;
  `route_asic` (`area_um2`) if the ASAP7 command is available.
- Q3: function at `sim_rtl` (`latency_cycles`, `cycles_per_elem`, `bytes_read`) against the
  dense baseline at N_IN = 5632, K = 704, 1056, 1408, on the real layer-10 capture
  (candidate) and on the testbench's vectors (candidate beside baseline).
- Q4: projection at `projection` (`speedup`, `end_to_end_speedup`) from the measured
  cycle components and column fraction, through a stated memory-bound model.

How to read the records: the dense baseline is declared as a point of the unit
(`study.toml [baseline] params = {DENSE = 1, K = "@N_IN"}`, variant `dense`), so since the
restudy (decisions.md) `asp sweep` runs it once and records it with each candidate's
parameters (`role: baseline`), and `asp results vs-baseline` pairs them; the candidate's
records carry `variant: hist-threshold`. The replaced insertion design has no records in
this repository: its cost was measured during development and is quoted in decisions.md
as such. Accuracy records come
from the injector's documents (`asp results import`): `dense` / `identity+fxp-int8row+exact`
are the float and int8 baselines.

## 9. Selection architectures considered (expected costs, as quantities)

Numbers here are predictions for N_IN = 5632, ACT_W = 8, to be contradicted by
measurement. "Selector state" counts flip-flops outside the MAC lanes.

| Candidate | Selector state (FF) | Comparators | Cycles per vector (selection) | Exact K, low-index ties |
|---|---|---|---|---|
| A. insertion list (replaced design) | 29·K (mag 8 + value 8 + index 13 per entry): 20,416 at K = 704, 40,832 at K = 1408 | K parallel 8-bit | N_IN + K | yes |
| B. sorting network over N_IN | ~N_IN·log²N_IN/4 ≈ 236k compare-exchange units | — | log² stages | yes |
| C. **histogram + threshold + filter** (chosen) | N_BINS·CNT_W = 129·13 = 1,677 + about 60 control | 1 shared + 129 bin decoders | 2·N_IN + (MAX_MAG − T) + c, c ≈ 8 | yes |
| D. bit-serial radix select (bisect T over 8 bit planes) | ~2·CNT_W | 1 | 9·N_IN | yes |
| E. fixed or calibrated threshold | ~CNT_W | 1 | N_IN | **no**: kept count varies per token, not the policy |

Expected for C: selector LUT roughly constant in K (only `take` and K widths change),
about 2,000–3,000 LUT at N_IN = 5632; A measured 57k LUT at K = 704 in the earlier run.
At K = 704 the scan stops near T ≈ 11 (the boundary magnitude on the layer-10 capture),
about 118 cycles. Weight bytes read per vector: K·N_OUT (12.5 % of dense at K = 704,
25 % at K = 1408), measured as `cols_read`.

**What would change the choice:** (a) the histogram's 129:1 read mux or the per-bin
counters missing 300 MHz or exceeding about 5k LUT (then a RAM-based histogram with a
forwarding register); (b) a landing spot whose column fetch is faster than N_IN/K
activations per column (then the two serial passes, not the column reads, set the time:
a P-lane histogram or overlapping pass 1 of the next vector with pass 2 of this one);
(c) a policy that tolerates an inexact K (then E is nearly free).
