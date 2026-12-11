# Relinking the bitstream on the card

In this snapshot `link/relink.sh` copies this tree (its committed state when it is a git
checkout) instead of cloning the source studies at their tags; the stages after the copy are
the ones below. The repeat link recorded in `evidence/relink/` ran from those clones.

The bitstream on the card is `link_1b_n2` (`dk_top.xclbin`, sha256
`fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec`, xclbin UUID
`35667bc7caf61573e120c6c1c143ae9d`), linked 2026-11-30 07:07 from this study at commit
`7258d8c` (tag `linked-1b-n2`). This page says what it was built from, how to build it again
from clean clones, what that costs, and what counts as the same result. Nothing in the
hardware sources changed after the link; this branch (`release-1b`) adds only the link's
inputs, scripts, evidence and documents.

## What the link is built from

| Part | Where | At |
|---|---|---|
| Sequencer, glue, the TAPA program `dk_top`, link and card scripts | this study (`dk-seq`) | `linked-1b-n2` = `7258d8c`; the scripts of `release-1b` |
| Element tasks, memory tasks, K/V quantiser | vendored copies under `hw/elem, hw/mem, hw/qkv/` (`dk-elem`, `dk-mem`, `dk-qkv`; sha256 per file in `study.toml`) | in this study's commit |
| Emulator, packer, layout | vendored under `kernel/` (`decode-kernel`) | in this study's commit |
| Attention unit `attn_k` (RTL) | `dk-attn`, exported at build time (`sim/export_units.sh`) | `2ddc49d` (its tag `linked-1b-n2`) |
| Linear engine, split form (RTL) | `lin4`, exported at build time | `7f72cca` (its tag `linked-1b-n2`) |
| Framework (`asp export`, `asp floorplan`, `asp slots`) | `agentsparse` | `03208d61` |
| Injector (imported by the framework's `asp export`; cloned beside it) | `torch-model-injector` | `2abdf61` (its integration branch when the framework pin was made) |
| Tools | TAPA 0.1.20250815; Vitis and Vivado 2023.2 (licensed); platform `xilinx_u280_gen3x16_xdma_1_202211_1` | |

## Inputs: committed, and regenerated

Committed in this study (nothing of these lives outside the repository any more):

| Input | File | Note |
|---|---|---|
| link settings | `link/link_1b_n2/settings.env` | `BUFFER=26 PLACE_DIR=SSI_SpreadLogic_high ROUTE_DIR=AggressiveExplore SLR_XOPT=1 POST_PPO=AggressiveExplore CAPS=0.81`, cores, the floorplan |
| the floorplan driver | `link/fp_1b.py` | solve in link 4's shape, then apply; `--floorplan` applies a solution |
| the floorplan the link used | `link/link_1b_n2/floorplan.json` | see "The floorplan" below |
| floorplan calibration | `link/link_1b_n2/cal/` | `phys_regions.tsv` and `floorplan.json` of the skeleton's link 4 |
| task areas | `link/link_1b_n2/areas/` | the rows the link used; `attn_task` is **hand-entered** (a table row plus a delta, its file says which) |
| pre-phys_opt hook | `link/ce_replicate.tcl` (+ `slr_xopt.tcl`) | |
| dry run of the pre-place Tcl | `link/dryrun_preplace.tcl` | the gate before placement |
| the gate's co-simulation call | `link/link_1b_n2/refused/`, `link/refused_call.py` | the refused call; K/V images zeros (a refused call reads none) |
| the original's applied top and pre-place Tcl | `link/link_1b_n2/applied.sha256` | digests the repeat is compared with |

Regenerated from the pins (all under `DK_WORK`, `link/paths.sh`):

| Output | Command | Tools | Original |
|---|---|---|---|
| RTL unit exports at NP = 22 (`units_np22/attn_rtl`, `l4*_rtl`) | `sim/export_units.sh` (called by `compile.sh`) | framework, Verilator | |
| TAPA work directory (`hw_l1b/work`) | `link/compile.sh l1b $DK_WORK/hw_l1b $DK_WORK/units_np22` | TAPA, **Vitis HLS** | 8 min at `JOBS=3` |
| host of the gate's call (`tapa_l1b/tapa_sim_l1b`) | `BUILD_ONLY=1 sim/tapa/run_l1b.sh $DK_WORK/tapa_l1b` | TAPA g++, Verilator | |
| the refused call | `python link/refused_call.py $DK_WORK/refused` | none | |
| out-of-context areas (optional: a fresh area table instead of the committed rows) | `link/ooc_tasks.tcl`, `ooc_rtl.tcl`, then `areas_json.py` | **Vivado** | 4 runs, 2026-11-28/29 |
| the floorplan calibration (optional) | link `dk-skel2` link 4 again, `asp fit link` | **Vivado** | |

Not regenerable here and not needed to link: the card images and references (`dk-export`,
Meta's weights and a GPU), needed only for the card evidence set.

## The command

    FW_REPO=<the framework repository> \
    INJ_REPO=<the injector repository> \
    DK_ENV_BIN=<bin directory of the hardware environment: python with the framework's
                dependencies, asp, Verilator> \
    TAPA_HOME=<TAPA 0.1.20250815 install root> \
    [XILINX_ROOT=/opt/xilinx] [CORES=0-23,56-63] [JOBS=8] \
    link/relink.sh <empty directory>

It returns at once and runs detached. Stages and their markers (`<dir>/mark/<stage>.DONE`, the
exit code on its first line; `<dir>/mark/ALL.DONE` at the end or at the first failure; logs in
`<dir>/log/`). Started again on the same directory, it resumes after the last stage that ended 0.

| Stage | What | Original wall time | Memory |
|---|---|---|---|
| copy | this tree (in this snapshot; the original run cloned the eight studies at `linked-1b-n2`), the framework at `03208d61`, the injector at `2abdf61` | under a minute | |
| compile | `compile.sh l1b` (exports, tapa compile, pack check) | 8 min (`JOBS=3`) | a few GB per HLS job |
| host | the gate's host binary | minutes (not timed on the day) | |
| refused | the gate's call | seconds | |
| pre | `link_1b.sh OUT pre`: connectivity, areas (`areas.json` byte-identical to the original's), the task graph checked against the original's (normalised digest), floorplan applied from the committed solution, adapters and relays, pack, `asp floorplan check`, the floorplanned `.xo` co-simulated on the refused call (diagnostic bench, 20 commands); then the applied top's and pre-place Tcl's digests | 8 min (6 of them the solve this run skips) | |
| opt | `link_1b.sh OUT opt`: v++ to `opt_design`, then the dry run of the pre-place Tcl | 1 h 09 + 13 min | synthesis runs in parallel, up to 10.4 GB each |
| gate | `DRYRUN_OK` and `ASP_FLOORPLAN_DONE n of n` in the dry run (884 of 884 on the day) | seconds | |
| place | `link_1b.sh OUT place`: v++ from `place_design` (place 1 h 09, phys_opt 25 min, route 3 h 16, post-route phys_opt 38 min, bitstream 10 min) | 6 h 09 | Vivado peak 28.3 GB |
| compare | `relink_compare.py`: `compare.md` in the link directory | seconds | |

Expected in all: **about 8 to 8.5 hours** with `CORES=0-23,56-63` (32 cores, as on the day);
longer on fewer cores (route is most of it). Start it with at least 40 GB of memory free. One
link slot (`asp slots run --kind link`) is taken by `opt` and `place`; the gate's co-simulation
takes a synth slot.

## The floorplan

`fp_1b.py` solves with AutoBridge and CBC. The optimum is not unique: from the committed inputs
two fresh solves (2026-12-02) each reported an optimal solution with the same tasks in the same
SLRs and the same wires crossing each SLR boundary (8,105 and 3,258), but split the upper SLRs'
halves differently (17 and 11 tasks in another half than the original; 19 between the two
re-runs). The settings file therefore names the original solution (`FLOORPLAN`), and applying
it reproduces the original floorplanned top byte for byte (`fp/apply/hdl/dk_top.v` after the
adapters' and relays' edits, and `preplace.tcl`; checked 2026-12-02, every other file of the
applied tree equal too, except the apply report that records paths). Set `FLOORPLAN` empty to
solve afresh: a valid floorplan, but a different placement problem, so not a repeat.

**What is asserted about the task graph.** A floorplan records the sha256 of the `graph.json` it
was solved with, and `asp floorplan apply` refuses any other file. A TAPA work directory
compiled again from the same sources in another directory has a different `graph.json`: on
2026-12-02 the regenerated graph (clean clones under the relink directory) differed from the
original only in the 15 `-I` include paths of its `cflags` (the clone's and the work
directory's locations); every task, port, FIFO and code text was equal. So `fp_1b.py
--floorplan` checks the regenerated graph against
`link_1b_n2/floorplan.json.graph-norm.sha256`: the sha256 of the original `graph.json` with
those include paths cut to their part below `dk-seq/` or `units_np22/` (`graph_norm`). Equal, it
rebases the copy's graph record on the new `graph.json` (the original record kept as
`rebased_from`) and apply proceeds; different, the `pre` stage stops: a real graph difference
is a finding, not something to rebase. After `pre`, `relink.sh` also checks the applied top and
pre-place Tcl against `applied.sha256` and stops before any Vivado run if they differ.

## What "same result" means

The bitstream will not be byte-identical (it carries build times and IDs; Vivado's placement
and routing depend on thread scheduling). A repeat is the same result when:

1. **Before any vendor tool:** the floorplanned top and the pre-place Tcl have the committed
   digests (`applied.sha256`; `compare.md` rows 1-2). This is exact.
2. **Timing:** v++ chooses a kernel clock of at least 298 MHz (the original: 299.8 MHz, after
   timing failed by 0.002 ns), that is, the bitstream's netlist has a worst slack in
   −0.25 to +0.10 ns. The original's slack was −0.093 ns after route and −0.002 ns after the
   post-route phys_opt; earlier links of nearly the same netlist with other directives landed
   at −0.475, −0.320 and −0.290 ns, so a repeat with the same directives may land a few tenths
   of a nanosecond either way. Outside the band it is a different (slower) bitstream, not a
   failed repeat of the design.
3. **Utilisation:** routed LUT, FF, BRAM and DSP within 1 % of the original (588,064 LUT,
   695,261 FF, 552.5 BRAM tiles, 874 DSP; `evidence/link/util_routed.txt`).
4. **The card evidence set** (not run by `relink.sh`; card runs take the card lock): every call
   of the original's set equal, bit for bit, to the same references (refused call, dense16,
   sparse2k, the seven long-context calls, sparse16k for 256 steps, sparse64k at budgets 70
   and 140, the dense64k 7-step prefix), and the per-token cycle counts of the probe-off runs
   within 0.5 % of `evidence/numbers.csv` (cycles do not depend on the clock except through
   memory latency); milliseconds scale with the measured clock. The original's driver is
   `evidence/scripts/n2_run.sh`: set its `XB` to the new xclbin and its paths to the card images
   and references (`dk-export`, `model/card_l1b.py`); `card/l1b_read.py` compares and
   `card/l1b_import.py` records.

## Limits

- The task areas are the link's own, partly older than the modules they size (some rows predate
  the last change of their task; `link_1b_n2/areas/README.md`), and the attention row is
  hand-entered. Fresh out-of-context areas would change the solve's inputs; with the committed
  `FLOORPLAN` the areas only feed the summary, not the floorplan.
- The original's TAPA work directory was compiled from an earlier commit of the same hardware
  sources (`git diff` of `sim/`, `hw/seq/`, `kernel/` between that commit and `7258d8c`: only
  `sim/rules_qkv.cpp`, a simulation driver not in the TAPA program).
- The gate's refused call has zero K/V images where the original pointed at an older image
  set's; the kernel refuses before reading them.
- Untested on 2026-12-02: the `compile`, `pre`, `opt` and `place` stages (they need Vitis HLS,
  Vivado or v++, not run by the builder of this page). Tested: shell syntax of every script,
  the `clone` stage, the floorplan driver's dry run and its solve and apply (open tools), the
  areas reproduction, `relink_compare.py` on the original link directory (every row "same" or
  within band), and in a clone made by the `clone` stage, the `host` stage's build (exports at
  the pins with the framework at `03208d61`, host binary linked) and the `refused` stage (its
  `call.txt` equal to the original's but for paths, `sbb.bin` byte-identical).
