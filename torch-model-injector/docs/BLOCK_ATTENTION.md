# Block-sparse attention: page-wise and cluster-wise, float and integer

`block_topk_attention` (`studies/tmi_studies/block_topk.py`, a study plugin: load it with
`--policy-path studies/tmi_studies`) reads only part of
the KV cache per query: the cache is cut into **blocks of 16 slots**, every block has
metadata, the query scores the metadata, and attention runs over the best `B` blocks
plus the newest tokens. The same policy is the float algorithm, its fake-quantized form,
and the integer operator a memory-side unit computes
(`studies/tmi_studies/units/block_attention.py`), so a card run is a change of `backend`.

**Measured** (2026-11-20, RTX A6000, float path unless stated, wikitext `--limit 8
--max-length 2048`, word perplexity scored in float32, `B = 16` blocks per query, every
layer sparse, per-head selection, the sink block on; cluster numbers are the mean of
K-means seeds 0 to 2): Llama-3.2-3B dense 10.169, free clusters 10.280, split clusters
10.353, pages 10.387; Llama-3.2-1B dense 12.599, free 12.789, split 12.914, pages 13.060;
TinyLlama-1.1B dense 14.790, pages 15.158, free and split clusters 15.61. So STARC's
ranking (clusters ahead of pages) held on both Llama models and not on TinyLlama, by
margins of 0.3 % to 3 % of perplexity on eight documents. The integer operator cost
almost nothing on TinyLlama (pages: golden 15.156 against float 15.158). The result
documents are kept with the study, not in this repository.

## Modes

| `mode` | blocks | metadata and score | always attended |
|---|---|---|---|
| `page` (Quest, arXiv:2406.10774) | 16 consecutive tokens | per-channel min and max of the keys; `sum_c max(q_c max_c, q_c min_c)` | the page holding `t` |
| `cluster` (STARC, ASPLOS '26) | 16 slots of one cluster of a 64-token segment | the centroid; `q . mu` | the current 64-token segment |
| `token` | single tokens | the exact `q . k` | the page holding `t` |

`token` is the upper bound of selection quality (the best `16 B` tokens). It is not a
block method: STARC's argument is that its tokens are scattered over many memory rows
(`rows_touched` in the statistics measures that).

**STARC, what is implemented as published** (section 5, Algorithm 1): cosine K-means with
`K = 4` per segment of `N = 64` tokens, random initialisation, at most 16 iterations,
keys only (values inherit the labels); a segment is clustered once it is complete and
never re-clustered; the tokens of the incomplete segment are attended in full; clusters
are ranked by `q . mu` and taken until the budget is spent, the last one truncated
(`cluster_fit: "free"`). Choices the paper leaves open: assignment by the dot product of
the normalised key with the stored centroid, and the centroid as the mean of its
normalised members, not re-normalised (Table 1 has no re-normalisation step); initial
centroids are distinct keys of the segment drawn from a fixed CPU generator; GQA models
select per query head (`gqa: "per_head"`) unless `gqa: "shared"`.
Not implemented: the PIM command mapping and the arithmetic-intensity choice of `K`
(section 4), the paper's dense first two layers (exclude them with the spec's
`exclude`).

**Departures for a block memory** (format A1 of `units/block_attention.py`: the unit
reads block `b` at `base + b * 1 KiB` and knows no cluster lengths): `cluster_fit: "balanced"`
(capacity-constrained assignment, exactly 16 keys per cluster: each unassigned key
proposes to its most similar non-full cluster, which keeps its most similar proposers)
or `"split"` (free clusters cut into 16-slot blocks; the last block of a cluster padded,
padding masked on the host; each block carries its cluster's centroid, so a cluster's
blocks tie and are taken in storage order, which reproduces STARC's truncation at block
granularity), or `"packed"` (the clusters of a segment laid out contiguously, ordered by
cluster and then position, and cut into 16-slot blocks with no padding: a block may hold the
tail of one cluster and the head of the next, every token of a selected block is attended,
and a segment is exactly `segment / 16` blocks, the page count). Packed block metadata,
`cluster_meta`: `"block"` (the centroid of the block's own 16 tokens), `"owner"` (the
centroid of the cluster owning most of its slots) or `"max"` (float path only: the best
score over the clusters the block overlaps, which is selecting clusters by centroid and
reading every block they overlap until `B` blocks are read). `"block"` and `"owner"` are one
int8 vector per block, so the integer operator is unchanged. On Llama-3.2-3B (same
setting as above, `B = 16`) packed `"block"` scored 10.327, `"owner"` 10.440 and `"max"`
10.324, against 10.280 for free clusters and 10.387 for pages; on TinyLlama `"max"` was
best of the three (15.076) and `"block"` worst (15.397).

**Sink block** (format A4; `sink_block: true`, page mode and free or split
clusters, float and integer paths): block 0 holds the first 16 tokens and is always
attended once complete, never a candidate; in cluster mode tokens 0-15 are stored as an
unclustered page block 0 and segment 0 clusters its other 48 tokens. Not part of either
paper; it removes most of the accuracy loss and the K-means seed sensitivity (attention
sinks: the first token holds about 0.4 of the dense attention mass in these models).
Without it, at the setting above, pages scored 15.354 on Llama-3.2-3B and 32.443 on
Llama-3.2-1B, and on TinyLlama the seed alone moved free clusters from 16.2 to 19.0.

## Causality

Teacher-forced evaluation scores token `t` exactly as a decode step at `t` would: pages
are candidates only when complete and before `t`'s page; a segment's clusters depend only
on its own keys and are used only by queries after it. `studies/tests/test_block_topk.py` checks
that changing every key and value after `t0` leaves every output up to `t0` unchanged, in
every mode. The integer paths use one **static per-channel key scale** (and one centroid
scale) per KV head, computed over the whole resident window (A1 fixes a static scale;
this is a calibration stand-in, not causal by construction).

## Integer operator (formats A1, A2, A3)

The descriptor beat carries `n_cand`, `n_dense` and (A4) `n_sink`: blocks `[0, n_sink)`
always attended, candidates `[n_sink, n_cand)`, then the dense blocks; entry 0 is the sink
block or filler, `E = SINK_MAX + B + DENSE_MAX` (`SINK_MAX = 0` is the earlier format).
Call 1 `select_and_score(q, meta, keys)`: per frame (`G` queries sharing one selection:
`G = 1` is one query head, A1; with `gqa: "shared"` the policy sends the `G` query heads
of a KV head, A2) the
descriptor `(n_cand, n_dense)`, block scores of blocks `[0, n_cand)`, the
`min(B, n_cand)` best by the block score summed over the frame's queries (ties to the
lower index), and `q_g . k` for all 16 slots of the selected and the `n_dense` dense
blocks, slot-major for `G > 1` (`score[e][s][g]`, A3). The host turns the scores into a softmax
(float32), folds the per-token value scale into the weights and quantizes them int16 per
query. Call 2 `weighted_gather(x, values)`: the exact sum of weights times values. Frame
formats, signatures and integer ranges: the module docstring of `units/block_attention.py`.

**Head width `D`** is a parameter of both calls (default 64, the A1 format). The policy
passes the model's head width: on Llama-3.2-3B (`D = 128`, `G = 3`) a query is four beats,
a block of keys is 2 KiB (two 1 KiB rows), page metadata is 256 B and centroids 128 B per
block, call 2 returns `128 G` int64, and `|q . k| <= 128 * 127**2` (22 bits). Nothing else
in the integer scheme depends on `D`.

Quantization (A1): keys int8 with one scale per channel per KV head, folded into the
query (`q'_c = q_c s_c`), which is then int8 per vector; page metadata the exact int8
min/max of the integer keys; centroids int8 in the key integer domain, one scale per KV
head; values int8 per token; weights int16 per query. A shared frame quantizes its `G`
queries with one scale (`shared_q_scale: "frame"`, the default), so its integer block-score
sum is the sum of the real scores; per-query scales (`"query"`) measured worse. `quant` on the float path applies
each of these alone (`{"q": true}`, ..., `"k_scale": "token"` for the per-token
alternative, `"q_meta_bits": 16` for a wider query in the metadata pass only) to measure
what each costs. `sink: 16` (float path only) always attends the first 16 tokens, to
measure what missing the attention sink costs; it is not part of either paper.

In cluster mode the queries of segment `s` see a cache whose blocks of earlier segments
are clustered and whose segment `s` is still four page blocks; the integer path builds
that layout per (KV head, segment), as a decoder would rewrite it.

## Use

```bash
tmi eval -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -t wikitext --limit 8 --max-length 2048 \
    --batch-size 1 --baseline --policy-path studies/tmi_studies \
    --spec '{"policy":"block_topk_attention","config":{"mode":"page","blocks":16}}' \
    --spec '{"policy":"block_topk_attention","config":{"mode":"cluster","cluster_fit":"split","blocks":16,"backend":"golden"}}'
```

Backends: `float` (default), `golden` (the operator in process, torch fast path,
`check_rows` frames per call recomputed by NumPy), `fake` (through the loopback runtime),
`sim`/`card` (through `agentsparse.runtime`, with
`backend_options.units = {"select": <unit>, "gather": <unit>}`). `capture` writes the
integer operands of named layers for testbenches. Batch size 1 only (blocks are aligned
to the start of the cache).

Statistics (`stats()`; "sparse rows" are queries with more candidates than `B`):
`mass_captured` (dense softmax mass of the attended tokens), `mean_attended_tokens`,
`mean_blocks_scored`, `mean_blocks_selected`, `mean_rows_touched` and `mean_row_runs`
(1 KiB memory rows of 16 keys touched by the selection, and runs of consecutive rows),
`mean_slot_fill` (real tokens per slot fetched), `transfer_ratio` (K, V and metadata bytes
against the dense unit), `kv_bytes_per_token_kv_head` (all query heads of a KV head:
what GQA sharing changes), `transfer_ratio_vs_shared_dense` (against reading every block
once per KV head, the GQA-shared dense baseline). Traffic by operand, per **fetch** (one
query of one fetch head: a query head with `gqa: "per_head"`, the `G`-query frame of a KV
head with `"shared"`; `fetch_heads_per_kv_head` says which), over every query and, with
`_sparse`, over the sparse rows: `k_bytes_per_fetch`, `v_bytes_per_fetch`,
`meta_bytes_per_fetch` (one entry per candidate block, sparse rows only),
`blocks_per_fetch` (16-slot blocks read: selected, dense, sink; every block in a dense
row), `overfetch_bytes_per_fetch` (K+V bytes of fetched slots with no visible token:
padding, the truncated tail of a free cluster, future slots of the newest block) and
`overfetch_sel_bytes_per_fetch` (the same, selected blocks only: what split-and-pad costs).
Bytes are block-granular (`16 D` per block of keys); rows (`row_bytes`, 1 KiB) only count
contiguity, so a 128-wide page spans two rows. On the integer paths `block_score_absmax`,
`token_score_absmax`, `acc_absmax`, `acc_bound_max`, `weight_max`,
`mean_boundary_tie_rate` (the B-th and (B+1)-th candidate tie: the tie rule decides),
`checked_frames`; `mean_sink_attended`, `mean_sink_mass` (position 0 attended, and its
dense mass); `mean_resident_blocks`, `resident_blocks_max`, `mean_blocks_per_segment`,
`blocks_per_segment_max` (the cache's block count: what sizes the unit's block capacity;
the open segment's pages are counted in blocks of `block` slots, and in cluster mode the
newest blocks start at the `segment` boundary: before 2026-11-21 these were fixed at 16
slots and 64 tokens, which mattered only for `block != 16` or `segment != 64` on a cache
whose open segment held more than 16 tokens).

In the run summary the `*_max` / `*_absmax` stats are maxima over layers (`max_<stat>`,
`Policy.max_stats`), counts are totals (`total_<stat>`), the rest means weighted by
`kv_bytes_dense`. The evidence record carries the traffic (`kv_bytes_per_token_kv_head`,
`dense_bytes_per_token_kv_head`, `transfer_ratio`, `transfer_ratio_vs_shared_dense`,
bytes and blocks per fetch), `mass_captured` and the sizing maxima
(`record_stats`). `tmi validate SPEC --run` checks the traffic invariants
(`traffic_invariants`: keys + values + metadata = total; at a budget above every
candidate count, ratio 1.0 against the dense unit and the fetch heads per KV head
against the GQA-shared dense read).
