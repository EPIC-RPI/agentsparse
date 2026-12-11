# Owed: what bears on a public claim about the bitstream on the card

Written 2026-12-02 on branch `release-1b` for the bitstream `link_1b_n2` (sha256 `fe78d8d2...`).
Each item: the claim it bears on, its state, and what it would take. "Done" items were cheap and
evidence-only and are done on this branch or a sibling `release-1b`. Items marked "carried" are
taken from the 2026-12-02 review of the decode-kernel studies with its sources and were not
re-checked here; the others were checked against the repositories on 2026-12-02.

## Done

| # | Item | Claim | What was done |
|---|---|---|---|
| 1 | Three negative-control records of the linked `dk-mem` (`808d739`) are broken runs counted as caught | "checks shown to fail" | marked broken in `dk-mem` branch `release-1b`, `results/BROKEN_RECORDS.md`; the decisions line "planted faults 2, 3, 7 each fail" is named there as not shown. Retraction and re-run: open item A below |
| 2 | The dense limit (last position <= 65,534 in dense mode) was stated only on an unmerged branch of the kernel study | "dense to 65,534" | `decode-kernel` branch `release-1b` merges `dense-limit` (contract 2.1, the tail limit) and `clk` (3.9, the clock words), text only; the host refusal is in this study's `card/l1b_call.py` (at the linked commit) |
| 3 | The depth rule 3.10 has no deadlock witness any more | "deadlock-free" claims | the merged contract 3.10 now says so (the shallow twin no longer deadlocks since `dk-qkv` `cfc807f`; the depths rest on their derivation, `dk_pack.sb_rsp_words`). State it as derived, not demonstrated |
| 9 | The agent-written share (78.7 %) was measured on the first bitstream | 78.7 % | re-run on this bitstream's routed checkpoint: **78.6 %** (85.5 % with the HLS templates); `provenance/link_1b_n2/` |
| 10 | Clock wording | "about 295 MHz" | `evidence/numbers.csv` rows clock-01..06: measured 294.96 MHz (range 294.86 to 295.12 over 12 calls); v++ chose 299.8 MHz; the xclbin's clock table and `xbutil` say 299 MHz; worst slack −0.093 ns after route, −0.002 ns after the post-route phys_opt the bitstream was written from |
| 11 | Rates and cycle counts not in any repository | ms a token, tokens a second | `evidence/` with `numbers.csv` (113 rows; 7 numbers of the notes have no committed source and are listed as such, value empty) |
| S2 | "Bit-exact against the emulator" needs its exact form | bit-exact claims | `evidence/README.md`, "What 'bit-exact' means here" |
| B1 | The link could not be rebuilt from any repository | reproducibility | `link/RELINK.md`, `link/relink.sh`, the link's inputs under `link/link_1b_n2/` (one repeat link has since run: `evidence/relink/`) |

## Open

| # | Item | Claim it bears on | What it would take |
|---|---|---|---|
| A (1) | Retract the three broken `dk-mem` records and re-run the three plants | "planted defects caught" for `kv_mem`/`attn_rmux` F4, F5 | after the framework fix (a bench that fails before its first comparison must not count as a catch): `asp results retract` of the three ids in `dk-mem`, the three plants re-run at `808d739` (minutes, C simulation), the study's design log line corrected. |
| B (4) | Mutation survivors: `spa_select` 24 survived (argued by hand), `spa_bounds` stopped at 98 of 102 with no record, `spa_smax_ybuf` 14 survived, `spa_rank` 5 survived, `lin4` split tasks one open (carried) | "planted defects caught" | list them in the published limits as they are; to close: finish `spa_bounds` (4 mutants, a record), and kill or argue each survivor in writing per mutant. |
| C (5) | Formal: the `op_spa` whole-engine property has no verdict in its budget; `spa_dot` "unknown at budget" (carried) | "formal proof" | say "bounded properties per module; one whole-engine property and `spa_dot` without a verdict"; a verdict needs a larger budget or a decomposition. |
| D (6) | No fault (refusal) cases were run on the card on this bitstream (12 of 12 in simulation; earlier bitstreams ran them on the card); only the refused-scalars call | error-path claims | the fault calls run on the card as they were on the earlier bitstreams (the presentation notes say they were; their driver was not checked here), on `fe78d8d2`: minutes of card time, under the card lock. |
| E (7) | Budget 35, budget tables with more tiers than lanes, deliberate boundary ties, `N_CAND_MAX`: simulation benches only (carried) | sparse-mode coverage | card calls with such tables need images and GPU references from `dk-export` (minutes of GPU time each) and card runs. |
| F (8) | Accuracy not re-measured on this bitstream: the task scores are GPU runs of the same integer model | any accuracy figure | say so beside every accuracy figure; a card-side accuracy run (task items through the card) is a new harness. |
| G (12) | `sim/kernel_sim.cpp` does not compile (a port-count static assertion), pre-existing (carried) | "how to run" | fix the simulation driver (not the hardware) or drop it from the published tree with a note. |
| H | The repeat link from clean clones had not run when this list was written. It ran afterwards, once: same result within the bands, 13 main calls and the refused call bit-exact on the card (`evidence/relink/`, `docs/evidence.md`); the calls it did not cover are in `docs/limits.md`. As first written: | "built from these sources" | someone starts `link/relink.sh` (about 8 to 8.5 h, 40 GB free), then the card evidence set on the new bitstream (`link/RELINK.md`, "same result"). one night of the machine |
| I (13) | The `attn_rmux` stall harness reports FAIL on a busy-cycle word no golden predicts (known; not a hang) (carried) | stall-harness claims | a golden for the word, or the harness told to skip timing words (as the card comparison does: `seq_table.TIMING_WORDS`). |
| J (14) | The HTML design page of the final attention unit reported 15 check problems, not examined (carried) | showcase | read the 15, fix or note them before the page is shown. |
| K | No verdict or dossier is written against this bitstream; the kernel study's dossier still says "no headline number yet"; unit verdicts predate the linked revisions (carried) | every summary | one verdict for the consolidated snapshot, written from `evidence/numbers.csv` and this list. |
| L | Numbers in the notes with no committed source (`evidence/numbers.csv`, group `unsourced`): the approximate floors (4.0 / 4.29 / 4.62 / 7.60 ms), the K/V ports busy 7 % of the attention phase, the 64k attention accounting (524k / 273k / 219k / 133k / 124k / 239k), the candidate pages a frame (1,019 / 4,091), the predicted savings (101k cycles; 9.9 to 10.3 ms), the top-K design's 192k cycles | the roofline argument and "what is left" | commit the floor arithmetic as a script over `kernel/` (`port_beats`) and the counters, and the attention accounting's simulation inputs and script (a scratch run today); or drop the numbers from public text. |
| M | The provenance figure is taken from the routed checkpoint, before the post-route phys_opt that the bitstream was written from (v++ keeps no later checkpoint) | 78.6 % | accept (a phys_opt moves a few cells) or re-run the link with a checkpoint written after that pass (item H could add it). |
