# Block-sparse attention operator: design note

Shared specification connecting the `block_topk_attention` policy and integer golden model in
`torch-model-injector` (`docs/BLOCK_ATTENTION.md`) with the hardware operator units built for
the `operator` slot ([`docs/design/operator-slot.md`](operator-slot.md)).

Sources: Quest (page-wise min/max key bounding) and STARC (ASPLOS 2026, CC-BY 4.0:
cluster-wise co-located KV blocks matched against cluster centroids).

## 1. Unified block mechanism & two-call division

Both schemes represent the KV cache as contiguous **blocks** of `BLK = 16` token slots with
compact per-block **metadata** (page mode: per-channel `min` and `max` of the block's keys;
cluster mode: block centroid), score the query against candidate metadata, select the top-`B`
blocks (ties to the lower block index), and attend over the selected blocks plus mandatory
dense blocks (such as an attention-sink block and the newest partial block).

To keep all card datapaths strictly integer while avoiding on-card floating-point `exp` in
this two-unit split:

1. **Call 1 — `select_and_score` `(q: stream, meta: resident, keys: resident) -> out`:**
   Computes block metadata scores, selects `min(B, n_cand)` candidate blocks (skipping the
   metadata pass when `B >= n_cand`, which serves as the dense baseline), and computes exact
   integer `q · k` token scores across selected and dense blocks. Operand 1 (`meta`) and
   operand 2 (`keys`) use distinct AXI tags (or fence metadata completion before key reads).
2. **Host softmax:** Masks padding and future slots, applies float softmax, and quantizes
   attention weights.
3. **Call 2 — `weighted_gather` `(indices_and_weights: stream, values: resident) -> out`:**
   Fetches the selected value blocks from HBM (values never cross PCIe) and accumulates the
   exact integer weighted sum.

## 2. Quantization & scale folding

- **Keys (`int8` symmetric, per-channel per KV head):** Key scales `s_c = absmax_t |K[t,c]| /
  127` are folded into the query on the host before quantizing `q'` (`q'_c = q_c * s_c`), so
  page min/max bounds remain exact in the integer domain and `q'_int · k_int` rescales by a
  single scalar per query. *(Measured on Wikitext 2048: per-channel key scales incur
  negligible perplexity delta relative to float keys.)*
- **Values (`int8` symmetric, per-token):** Per-token value scales `s_v[t]` are folded into
  the host softmax weights (`w'_t = p_t * s_v[t]`), quantized to `int16` symmetric per query,
  and accumulated into `int64` lanes.

## 3. Fixed-slot clustering (`split-and-pad` vs `packed`)

Hardware addresses block `b` at `base + b * block_bytes` (`BLK = 16`). Because published
STARC clusters have variable sizes:

- **Balanced k-means (`16` tokens forced per cluster) was rejected:** perplexity collapsed
  at small budgets (`353` vs `20.2` at `B = 16` on TinyLlama).
- **`split-and-pad`:** Variable clusters are sliced into 16-slot blocks and zero-padded
  (~0.67 valid tokens/slot, increasing candidate block count to ~190 at 2048 context;
  hardware capacity `N_BLK_MAX = 256`). Padding slots are masked on the host.
- **`packed` clusters (`cluster_fit = "packed"` in `torch-model-injector`):** Tokens are
  sorted by cluster ID and sliced into full 16-slot blocks with zero padding (`block`,
  `owner`, or `max` centroid metadata; evaluated on Llama-3.2-3B in
  `torch-model-injector/docs/results/attn-block-llama32-3b/`).

## 4. Frame layout & grouped-query (`G`) ordering

Each Call 1 frame starts with `{n_cand[15:0], n_dense[31:16]}` followed by `G` query vectors
sharing one KV head (`G = 1` per-head; `G = 8` on TinyLlama; `G = 3` on Llama-3.2-3B, reading
selected KV blocks once per KV group instead of `G` times).

For `G > 1`, Call 1 output scores and Call 2 input weights are ordered **slot-major**
(`score[entry][slot][g]`, placing all `G` queries of one token adjacent as each key/value
beat streams in) so neither hardware unit needs an on-chip transpose/reorder buffer; Call 2's
final output remains `G * D` `int64` values produced once at completion.

**The hardware implements `G = 1` only.** The slot-major layout above is the seam for
`G > 1`; at `G = 8` one lane array would process each beat `G` times (about `G` times the
cycles for `1/G` of the key bytes). That is documented, not built.

**Causality per query** travels in the input frame: `n_cand` candidate blocks `[0, n_cand)`
and `n_dense` blocks `[n_cand, n_cand + n_dense)` always attended. Page mode at position `t`:
`n_cand = t // 16`, `n_dense = 1`; cluster mode: `n_cand = 4 * (t // 64)`, `n_dense` = the
blocks of the current segment. The card selects `min(B, n_cand)` candidates (ties to the lower
index) and scores every slot of the selected and dense blocks; future and padding slots
are masked on the host. `B >= n_cand` reads every block with no metadata pass: the dense
baseline.

## 5. Scope & honesty

Evaluating this operator on an Alveo U280 HBM pseudo-channel measures bit-exact integer
function and burst-level HBM traffic against the dense baseline in the same slot; it does
not model row-granular in-DRAM PIM execution and makes no end-to-end host wall-clock speed
claim (`docs/host-overhead.md`).
