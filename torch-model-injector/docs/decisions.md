# Decisions

Dated decisions that are not derivable from the code; newest first. Each names its
evidence: the tests that hold it, and for measured decisions the runs it rests on (the
result documents of those runs are kept with their studies, not in this repository).

## 2026-11-21 — Result documents: labels, summaries, provenance, traffic checks

Evidence: `tests/test_records.py`, `studies/tests/test_block_param.py`,
`studies/tests/test_traffic_check.py`, `tests/test_sweep.py`; prompted by defects the
precision-scaled paged-attention study found in these tools.

1. **Labels show every boolean and list.** `key` for true, `no<key>` for false, list items
   joined. Before, a true boolean vanished, so `sink_block: true` and its absence shared a
   label and a record `variant` (a factor three in perplexity on Llama-3.2-3B packed
   clusters). Existing documents are not rewritten: their `variant` stays as written, and
   re-importing one is still a duplicate of its first import. A re-run of an old spec
   with a true boolean gets a new `variant` (and, without `--label`, a new file name), so
   it is a separate design point from the old record in `asp`'s "latest per point";
   retract the old record when replacing it. Pairing against baselines does not use
   `variant`. The studies' `run.sh` scripts pass `--label`, so their file names do not
   change.
2. **A worst case is never averaged.** `summarize` reports `max_` and no `mean_` for a
   declared maximum or a stat named `*_max` / `*_absmax`, unless the policy declares it a
   rate. Documents written before carry `mean_` of per-layer maxima
   (`mean_resident_blocks_max`, `mean_acc_hwm_max`): read those from `per_target`.
3. **Layer weights are declared and reported.** `Policy.weight_stat` (default per kind);
   `summary.weighting` says `unweighted (no target carries <stat>)` on fallback and
   `unweighted_stats` lists the stats. `identity_attention` documents now say so (it
   reports no `kv_bytes_dense`): their means were always unweighted.
4. **Provenance is read when the process starts.** `_run_meta.torch_model_injector_commit`
   (bare short commit) and `torch_model_injector_dirty` come from the checkout as the
   evaluator was imported; `*_at_end` keys appear only when the checkout moved during the
   run. Both go into `record.tools`. Older documents: `<commit>+dirty`, read at write
   time.
5. **Traffic claims are checked by the policy's own invariants**, on synthetic operands
   (no model), by `tmi validate --run` and the policies' tests; neither attention policy
   breaks one at the tested settings. Synthetic operands check bookkeeping, not accuracy.
6. **Peak counters are maximised.** Per-target `counters.sums` maximise `*_max` counters
   (summed before: `res_occ_max` read 408 over 24 samples); run totals now carry the
   counter sums, `res_active_cycles` included.

## 2026-11-20 — Fixed-point path: where quantization happens, and how "exact" is kept

Evidence: `tests/test_fixed_point.py`; runs of `topk_activation` on TinyLlama's
`down_proj` (wikitext, float and fixed point, RTX A6000, 2026-11).

1. **The input is quantized at the target's entry, before the policy.** The
   policy then selects among the values the integer unit receives (a top-k
   unit sees int8 activations), and the twin re-quantizes what the policy
   passes to `module(x)`. For masking policies this gives the same integers
   (each row's absmax survives a top-k with k ≥ 1). Ties among equal int8
   magnitudes are broken by `torch.topk`, not by the unit's rule; a study's
   agreement check must state its tie rule.
2. **"Exact" is exact.** int8 × int8 sums over 5632 inputs reach 9.1·10^7 >
   2^24, so one float32 matmul is not exact in the worst case. The matmul runs
   in float32 over input chunks of at most ⌊2^24 / qmax²⌋ = 1040 columns
   (every partial sum an integer below 2^24) with TF32 off, chunks summed in
   float64; the all-±127 worst case is a test.
3. **Cells are tabulated, not called per product.** An int8 cell is called
   once, vectorised, on all 255 × 255 operand pairs (`65,025` pairs); the table is
   built on first use and shared across targets with the same cell and `qmax`.
   *(Updated: the initial per-product GPU gather was superseded as the `--cell-mode
   auto` default by exact residual-table indicator matmuls in `STREAMING.md` §1,
   and synthesized cell netlists also support `correction` and `bitslice` GPU
   emulation in `NETLIST_EMULATION.md`; `gather` remains available as a
   reference mode, and `direct` handles wider or stateful cells.)*
4. **`--spec` stays one flag.** `tmi eval --spec` already took policy specs;
   a shared specification is told apart by content (`format` present, no
   `policy`/`clauses`), which never overlaps.

## 2026-09-07 — Hardware-friendly SparQ step-1 selection

Evidence: 43 wikitext runs at 8192 tokens and 12 RULER-SQuAD runs at 4096 on
Llama-3.2-3B (`--limit 16` and `--limit 100`, RTX A6000, scored in the model dtype, as
`docs/EVAL_PROTOCOL.md` was then); the numbers below are word perplexity on wikitext
unless stated (dense baseline 10.0). Context: U280 HBM measurements of an agent-written
HLS attention core showing that SparQ's row-major channel gather is 1.5× slower than
dense while a channel-major layout is 2.8× faster (`studies/tmi_studies/hwcost.py`).

1. **Position blocks are out: `b = 1`.** Every hardware sweep point
   (b ∈ {8, 16, 32}) is unusable on accuracy (word ppl 170–1400 vs 10.0), and
   the paper's own channel selection collapses at b ≥ 4 (35.5 at b = 4,
   138 at b = 8). The step-2 fetch stays a per-row gather (b = 2 is the only
   tolerable coarsening, +0.85 ppl). The hardware's `k_blocks` vocabulary is
   kept but only `b = 1` (k_blocks = k) is recommended.
2. **Channel groups must respect RoPE pairs, and are then calibrated, not
   selected at runtime.** Naive aligned groups of 16 give 27.0. Ordering the
   channels so that RoPE pairs (i, i + 64) are adjacent and calibrated
   frequency decides the order (`tmi calibrate --pairs interleave`, 16
   wikitext-2 *train* documents, 31 s) gives 11.01 for 2 of 8 groups and
   11.06 for **one static group of 32** per (layer, KV head); one static group
   of 64 gives 10.17 (better than the paper's r = 32 at 1.6× its bytes). The
   permutation is a fixed wiring in the cache writer and the q path; it is
   applied to post-RoPE q/K (exact; the pair-preserving "halves" order is the
   variant that folds into W_q/W_k rows given per-head rotary tables).
3. **Layout: a single split copy of K, no duplication.** With a static channel
   set the r selected channels are stored channel-major (step 1 = one 128 KB
   run per KV head at n = 4096, no runtime top-|q|) and the other 128 − r
   channels row-major; step 2 reads two pieces per row. Same step-1 read as
   the duplicated copy, one copy of K, two pieces per written row. Tiled
   b × g layouts lose at b = 1 (d/g pieces per row).
4. **Temporal reuse of the channel set is free; of the position set it is a
   knob.** Recomputing the channel set every 4 tokens costs ≤ 0.2 ppl (and is
   moot for the static set). Reusing the position set halves step-1 bytes for
   +0.7 ppl (T = 2) to +1.6 ppl and −0.04 F1 (T = 4): offered to the hardware
   as an option, not in the default configuration.
   The RULER-SQuAD task (dense prefill, 32 decode tokens) does not see the
   block-side cost at all (b = 8 scores 0.72 vs 0.69 dense) while wikitext
   does (527 vs 10.0); the wikitext regime is the binding one for accuracy
   claims about the decode read pattern, and both are always reported.
5. **The cost model's request-efficiency curve is two curves.** The hardware side's
   55 %→99 % summary reproduces the tiled silicon anchors but underestimates
   the row-major gather 2×; an anchor-fitted curve (31 % at 2 beats/request)
   is reported alongside, and every µs is labelled an estimate
   (`hwcost.HBMModel`).
6. **Not adopted:** hierarchical selection (nothing left to
   refine once the static set matches dynamic selection), r = 16 in any form
   (26.2 with the best order; the channel-side cliff of the r = 16 runs in
   `docs/EVAL_PROTOCOL.md`'s Llama-3.2 setting), and the
   pair-preserving "halves" order for g = 64 (it cannot move anything).
