# Limits

What this snapshot does not show, and what a reader should not take from it. Most items
are carried from `evidence/OWED.md`, which gives each one with what it would take to
close; the others name their source.

## Not checked from outside

- **No independent audit.** Nobody outside the project has audited the evidence set, the
  scripts that compared it, the cycle and rate figures or the accuracy figures. The
  comparisons were written and run by the same agent-driven project that built the design.
- **The kernel and its reference share one reading of Meta's format.** The hardware is
  checked against the project's own emulator; a misread convention of Meta's published
  checkpoint (row order, scale format, rotary scaling, the Hadamard's placement) would pass
  every card check. Meta's own arithmetic, transcribed into `model/export/meta_ref.py`, and a GPU mirror
  of the integer model reduce this risk without removing it.
- **The reference of the card calls is a GPU mirror of the emulator**, tied to the NumPy
  emulator directly on two calls, on earlier bitstreams. The rounding rule at exact halves
  was exercised at four of the quantisers, not at `down_in`, `head_in`, `k`, `o_in` and `v`
  (`evidence/README.md`, "What 'bit-exact' means here").
- **The quantisers' codes were not compared on the card.** The card calls compare each
  step's token, fed-back token, top-two ids and values, the appended K/V words and, at probe
  level 2, the block inputs. The eleven quantiser-code and zero-point probes are read back
  but the references hold none ("the reference has no such probe" in every probe-2
  `read.log`). Of the status block only the magic word, the status, the step count and five
  echoed scalars are checked (`card/l1b_read.py`; `docs/evidence.md`, "What 'equal'
  means").
- **No verdict against this bitstream.** No verdict or dossier was written for the linked
  design; the kernel study's own dossier predates it. The units' verdicts, mutation runs and
  formal results predate the hardware that was linked: after each unit's last verdict the
  hardware changed in the attention unit (6 files: `spa_bounds`, `spa_rank`, `spa_scores`,
  `spa_select`, `spa_smax_ybuf` and a generated header), the linear engine (1: `l4_tcoll`),
  the element tasks (23, among them `d_argmax`, `d_hadq`, `d_rope`) and the memory tasks
  (19, among them `attn_rmux`, `kv_app`, `kv_mem`); the K/V quantiser has no verdict. Their
  benches were re-run at the linked revisions (`docs/reproduce.md`), their verdicts were
  not rewritten (`evidence/OWED.md` item K).
- **The records were made in the studies' own repositories**, whose history is not in this
  snapshot: a record's `source` commit cannot be checked here, and the framework commit the
  records name (`0.2.0.dev0+03208d61`) is one of the project's development repository, not
  of the public one.

## Not run on this bitstream

- **No fault cases.** The kernel's refusal paths pass in simulation (12 of 12 fault
  calls); the project's notes say they also ran on the card on earlier bitstreams, which
  this snapshot does not show. On this bitstream only the refused-scalars call ran
  (`20261130T071715-92f0ca`).
- **Accuracy.** Task scores and perplexities are GPU runs of the same integer model, not
  runs of this bitstream. A card-side accuracy run would need a harness that does not
  exist.
- **Sparse-mode coverage.** Budget B35, budget tables with more tiers than the unit has
  lanes, deliberate ties at a selection boundary and the candidate limit `N_CAND_MAX` were
  checked in unit simulation only. The card set uses budgets B70 and B140.
- **Page selection at short contexts.** The sparse calls at 200, 512 and 1,024 tokens
  have fewer candidate pages (at most 59) than the budget B70 holds, so every candidate is
  read and the selection is not exercised; the sparse calls from 2,048 tokens up are the
  ones that select.
- **The measured clock is a ratio, and it is lower than the configured one.** 294.96 MHz is
  the cycle counter's count over the host-timed kernel time; the xclbin's clock table and
  `xbutil` say 299 MHz (v++ chose 299.8). The 1.4 % between them is not explained here
  (`evidence/numbers.csv`, `clock-01` to `clock-03`).
- **The repeat link's card run** covered the refused call and the 13 main calls, not the
  six calls at 200 to 1,024 tokens nor the two 1,024-step generations
  (`docs/evidence.md`, "The repeat link").

## Checks that are weaker than they look

- **Three negative-control records of the memory tasks are broken runs counted as
  caught**: the bench failed before any comparison (it could not open its vector file), and
  the framework of the time counted that as a catch. They are not retracted; the planted
  faults 2, 3 and 7 of `kv_mem` and `attn_rmux` are therefore not shown to be caught
  (`evidence/BROKEN_RECORDS_dk-mem.md`).
- **Mutation survivors.** In the attention unit, `spa_select` leaves 24 mutants alive
  (argued by hand), `spa_smax_ybuf` 14 and `spa_rank` 5; the `spa_bounds` run stopped at 98
  of 102 mutants with no record; one survivor of the linear engine's split tasks is open.
  The mutation records themselves stayed in the studies' repositories.
- **Formal properties are bounded and per module.** The attention engine's whole-engine
  property and `spa_dot` have no verdict within their budget.
- **Deadlock freedom of the FIFO depths is derived, not demonstrated.** The shallow
  variant that once deadlocked no longer does since a revision of the K/V quantiser, so the
  depths rest on their derivation (`dk_pack.sb_rsp_words`), with no failing witness.
- **The `attn_rmux` stall harness reports FAIL** on a busy-cycle counter word that no
  golden model predicts. It is a timing word, not a hang, and the card comparison skips
  timing words.
- **The design browsers' check problems were not examined.** Generated from this snapshot,
  `hw/lin4/design.html` reported 22 and `hw/attn/design.html` 17 places where a
  walkthrough's claim did not match the RTL or the records (the attention study's own page
  had reported 15: `evidence/OWED.md` item J). Nobody has sorted real mismatches from
  stale text.
- **The threaded software kernel is not here.** The integration study's `sim/kernel_sim.cpp`
  no longer compiles (a port-count assertion) and was left out with its driver
  `sim/run.sh`; comments in `sim/check_sim.py`, `sim/make_inputs.py`, `sim/kernel_parts.h`,
  `sim/standins.h` and `sim/write_rundir.py` say so. The TAPA software simulation replaces
  it (`evidence/OWED.md` item G). The two older toy stand-in graphs of `sim/tapa/run.sh` no
  longer compile either (they did not in the study); its `DK_ONLY=du` path runs.

## Limits of the design

- One model (Llama-3.2-1B in Meta's SpinQuant INT4 export), one card (Alveo U280, HBM
  only), batch 1, greedy decoding, decode only: the prompt's K/V state is built off the
  card. `eos` is read but never stops a call.
- **Context.** 4,096 candidate pages of 16 tokens make 65,536 positions the limit of this
  build. In dense mode the last position must be at most 65,534: a frame's tail length is
  a 16-bit descriptor field, which wraps one position earlier. The kernel's own scalar
  checks do not test this; the host script refuses such a call (`card/l1b_call.py`). On an
  earlier bitstream a dense call past it ran its first seven steps exactly and returned
  status 6 at the eighth.
- **The activation quantiser is the kernel's own**, not bit-equal to Meta's; the effect
  was measured on GPU emulators only (`docs/definition.md`, section 8).

## The build

- **A fresh floorplan solve is not deterministic.** From the committed inputs two fresh
  solves each reported an optimum with the same tasks in the same SLRs and the same wires
  across each SLR boundary, but split the upper SLRs' halves differently. The link
  therefore applies the committed solution; a fresh solve gives a valid floorplan but a
  different placement problem, not a repeat (`link/RELINK.md`, "The floorplan").
- **Task areas.** The out-of-context areas fed to the floorplan are partly older than the
  modules they size, and the attention task's row was entered by hand (a table row plus a
  delta). With the committed floorplan they feed only the summary
  (`link/link_1b_n2/areas/README.md`).
- **The bitstream is not reproducible byte for byte**: it carries build times and IDs, and
  Vivado's placement and routing depend on thread scheduling. "Same result" is defined by
  bands of clock, slack and utilisation and by the card evidence set (`link/RELINK.md`).
- **The utilisation breakdown by origin** is taken from the routed checkpoint, before the
  post-route optimisation that the bitstream was written from; v++ keeps no later
  checkpoint (`provenance/link_1b_n2/README.md`).
- The TAPA work directory of the original link was compiled from an earlier commit of the
  same hardware sources; the difference is one simulation driver that is not part of the
  TAPA program (`link/RELINK.md`, "Limits").

## Numbers stated elsewhere in the project without a source here

These figures appeared in the project's notes or talks; this snapshot carries no script or
record that produces them, so they are not claims of this snapshot. They are kept in
`evidence/numbers.csv` as rows with an empty value and status `unsourced`.

| Row | Figure as stated elsewhere |
|---|---|
| `unsourced-01` | an approximate floor of 4.0 / 4.29 / 4.62 / 7.60 ms a token (dense 16, B70 16k, B70 64k, dense 16k), every weight and K/V byte read once at one beat a cycle a port |
| `unsourced-02` | the K/V ports busy 7 % of the attention phase (previous bitstream, 64k) |
| `unsourced-03` | the attention cycles a token at 64k B70 by cause: 524k centroid read, 273k selection, 219k page reads, 133k held responses, 124k frame supply, 239k unexplained |
| `unsourced-04` | 1,019 and 4,091 candidate pages a ranked frame at 16k and 64k |
| `unsourced-05` | a predicted saving of about 101k attention cycles a token at context 16 (the measured saving, 103,755 cycles, is row `ratio-07`) |
| `unsourced-06` | a predicted 9.9 to 10.3 ms a token at 64k after the selection rewrite |
| `unsourced-07` | about 192k cycles a token at 64k for a top-K list design that was not built |
