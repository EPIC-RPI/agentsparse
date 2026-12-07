# Multi-SLR floorplanning of a Vitis link (`asp floorplan`)

A kernel that fills more than one die (SLR) of a multi-SLR part loses its clock in the
link when Vivado places it without guidance: tasks crowd one SLR, streams and control
wires cross SLRs unregistered, one reset net fans out from the platform's reset block to
every die. `asp floorplan` wraps an open recipe for this: **AutoBridge** (MIT; the
floorplanner of TAPA) with the open **CBC** solver assigns tasks to SLRs, and a rewrite of
the kernel's top level pipelines every crossing and pins every cell to its SLR. No
licensed floorplanner is involved. AutoBridge and TAPA are external tools, found through
the site file (`docs/site-setup.md`: `autobridge_python`, `tools.tapa`); the framework does
not vendor them.

It is meant for a designer who already knows why the link missed its clock and wants the
floorplan done mechanically, the same way every time. It is not a timing-closure oracle:
the recipe removes the inter-SLR causes, and what remains (paths inside a task) needs the
task's own pipelining or an implementation strategy.

## Status

What has been linked, met its clock and run on the U280 card, per option. The links are
of two kernels, neither in this repository (below, "Where the numbers come from").

| Option | Linked with `asp floorplan` | 300 MHz | On the card | Checked without a link |
|---|---|---|---|---|
| Whole-SLR floorplan (`--slots slr`, the default), `--reset-tree slr` (the default) | yes: the adapted FlexLLM kernel (link 2) | no: failing reset endpoints (294) | ran, output correct | unit tests; functional simulation before and after apply |
| Whole-SLR floorplan, `--reset-tree task` | yes: the adapted FlexLLM kernel (link 3); our decode kernel's memory side (links A and B) | link A yes (WNS 0.000 ns); link B no (189 MHz, one congested task); link 3 no (60 failing reset endpoints) | all three ran; link 3's output equal byte for byte to link 2's | as above, both reset trees |
| Rule 1's occupancy calibration (`--occupancy-from`, `--max-occupancy`) | measured on link 1, which wrote no bitstream (a DDR controller's clock) | | | unit tests |
| Half-SLR slots (`--slots half`, `--balance`, `--whole-slr`, `--pin`) | yes: our full decode kernel's links (`--slots half --whole-slr 0`) | no: v++ scaled the kernel clock to between 262.6 and 299.8 MHz (the last measured at 294.9 MHz on the card) | each ran, output equal to the kernel's emulator | unit tests; real AutoBridge solves; functional simulation of a half-SLR apply |

### Where the numbers come from

The measured numbers on this page are from routed links on the U280
(`xilinx_u280_gen3x16_xdma_1_202211_1`) of two kernels that are not in this repository;
read them as one group's measurements, not as a benchmark:

- **links 2 and 3**: an adapted copy of the FlexLLM decode kernel, a published
  task-parallel (TAPA) design, which we used to develop this tool: our attention unit in
  place of its attention tasks and every memory port on HBM. Link 2 used
  `--reset-tree slr`, link 3 `--reset-tree task`; otherwise the same.
- **link 1**: the memory side of our own decode kernel, whole-SLR floorplan that held
  SLR0 at 94.6 % of its slices; no bitstream (the DDR[0] controller's clock failed). It
  calibrated rule 1.
- **link A**: the same memory side with 32 HBM masters and no DDR, whole-SLR floorplan,
  `--reset-tree task`; met 300 MHz and ran on the card. It calibrated the per-half
  occupancy model.
- **link B**: another configuration of that memory side, 12 HBM masters, same form;
  routed but missed 300 MHz (scaled to 189 MHz; the bitstream works on the card). With
  link A, it set the crossing thresholds.
- **the decode kernel's full links**: our whole Llama-3.2-1B decode kernel, floorplanned
  with half-SLR slots; the status of that kernel is in [`ROADMAP.md`](ROADMAP.md).

## When to use it

- The kernel is a dataflow of tasks (TAPA, or hand-written RTL with a clear task graph)
  linked with `v++` on a multi-SLR Alveo shell, and its area reaches beyond one SLR.
- The link's routed timing shows SLR crossings in the worst paths, or the kernel's SLR is
  crowded while others are nearly empty (`asp fit link <routed .dcp>` shows both:
  `cross SLR` in the failing-endpoint table, the footprint per clock region).
- Not for a kernel that fits one SLR: `asp fit` and a single pblock answer that.

The recipe's five rules come from links of the FlexLLM decode kernel (unchanged, with its
memory ports moved to HBM) made with scripts before this command existed; this command's
rewrite reproduces them. The clock and area
numbers on this page are from the links listed above ("Where the numbers come from").

## The three steps

A run you can do without Vivado, with its output: [`examples/README.md`](examples/README.md)
(`examples/floorplan/run.sh`, a hand-written task graph on the U280 model the package
ships).

```bash
# 1. once per (board, shell): any routed checkpoint of any link on it (a link-kind slot)
asp floorplan calibrate <impl_1>/level0_wrapper_routed.dcp --out cal/ \
    --memory "HBM=0,DDR[0]=0,DDR[1]=1"
# 2. the floorplan (seconds to minutes; no vendor tool); a new --out each time
asp floorplan solve --platform cal/platform.json --tapa <tapa work dir> \
    --areas cal/tasks.json --connectivity link.ini --out fp/ [--shell <platform>]
# 3. a rewritten copy of the work directory and the pre-place Tcl (TAPA designs)
asp floorplan apply <tapa work dir> --floorplan fp/floorplan.json --out work_fp \
    --platform cal/platform.json --connectivity link.ini
# 4. the functional check (below), then pack and link
asp slots run --kind synth -- tapa --work-dir work_fp pack -o work_fp.xo   # no exported RTL unit
asp export pack work_fp --export EXP_T ... --out work_fp.xo                # with exported units
asp floorplan check work_fp work_fp.xo     # the .xo holds the rewritten top and the helpers
asp slots run --kind link -- v++ -l ... \
    --vivado.prop run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=work_fp/asp_floorplan/preplace.tcl work_fp.xo
```

`tapa pack` runs Vivado (IP packaging), so it takes a host slot. Pack the rewritten copy
alone: a `tapa synth` after `apply` regenerates the top and drops the rewrite (a script
that runs `synth ... pack` in one call cannot be reused). A design with custom-RTL tasks
from `asp export rtl --wrap tapa` packs with `asp export pack` on `apply`'s output: the
order is apply, then pack. `apply` records in `asp_floorplan/report.json`
`written` the files it put in `hdl/` (the rewritten top and the three helper modules) with
their sha256; the pack accepts exactly those, as written (an edited one, or an apply that
records no list, is refused: apply again), keeps all its other checks (every instantiated
module defined, the helpers and TAPA's relay stations among the definitions; the export
macro table; the `.xo`'s content), and `asp floorplan check` then finds the rewritten top
in the `.xo`. Before, the pack refused the helpers as RTL the compile does not write. Run
end to end (`tests/test_tapa_flow.py`, a vendor test): compile, apply over two SLRs with a
detached exported cell and a frames-call unit outside the control SLR, pack, check,
co-simulation equal to the expected words, a planted fault failing. Not seen by the pack:
a `tapa compile` of the source work directory after apply (the copy apply wrote is what
is packed; compile again means apply again). The pre-place Tcl states how many cell
patterns it pins and stops the link with an error when a pblock is missing, a pattern
matches no cell (or a named cell more than one), or fewer were pinned; its last line in
the Vivado log is `ASP_FLOORPLAN_DONE <n> of <n> patterns, <cells> cells`.

**calibrate** opens the checkpoint in Vivado (`hwtools/tcl/floorplan_calibrate.tcl`, in a
host slot of the `link` kind with the memory sized from the checkpoint, as `asp fit link`
sizes its own: a 679 MB routed checkpoint peaked at 16.9 GB, above the `impl` kind's
16 GB) and writes, per clock region, the sites the platform's dynamic
region (`pblock_dynamic_SLR<n>`) offers there and what the platform's own logic (the HBM
subsystem, clocking, interconnect, any other compute unit) holds on them: the
**platform model** `platform.json`. Sites are counted by name (`SLICE_X*`, `RAMB18_X*`,
`URAM288_X*`, `DSP48E2_X*`), cells by `REF_NAME`, DSPs by the sites they take. With the
kernel's cell found (as `asp fit link` finds it, or `--scope`), it also writes each task's
routed area, `tasks.json` (`report_utilization -hierarchical -hierarchical_depth 2`: depth
1 stops at the reconfigurable wrapper `inst/inst`). `--memory` records which SLR each
memory is in (`platforminfo -p <platform>` lists them); `solve` needs it for every memory
the connectivity binds. The model names its shell, read from the link's files beside the
checkpoint (`*.xclbin.info`, or the v++ command line under `_x/link/int`) or given with
`--shell`. The Tcl's files of an earlier run in `--out` are removed before Vivado starts,
a report the Tcl could not write (`AGENTSPARSE_FLOORPLAN_FAILED`) is an error, and task
areas are read only when a kernel cell was found (then at least one must be read).
`--platform FILE` merges into an existing model: one file per (part, shell) holds both
this and the regions `asp fit link --write-region` measures (`asp fit --region FILE:SLR1`
confines a fit run to any of them). A merge from another shell, from a reading that names
no part, from a reading without a shell into a file that names one, or one whose region
has other ranges (another shell's layout) is refused; `asp fit link --write-region`
settles the shell before Vivado reads the checkpoint, and when neither the link's files nor
`--shell` nor the file name one it writes the model without a shell, with a warning (as
before shells were recorded: `asp fit` reads it, `solve` asks for a shell); each region and the clock-region table record the checkpoint they came from.

**solve** builds AutoBridge's input from the platform model, the task graph (from TAPA's
`graph.json`, `report.json` and generated top; or a file, below) and the `sp=` lines of the
connectivity file, and runs AutoBridge in its own interpreter (`floorplan/ab_driver.py`)
with a device built from the model in place of AutoBridge's built-in tables (which know
only the U250 and U280 of the 2019.2/2020.1 shells and miss what the 2022.1 shell takes in
SLR0). Task areas are the routed ones where calibrate measured them, else HLS's estimate
(`floorplan.json` says how many of each). A custom-RTL task (TAPA's
`templates_info.json`) has no HLS estimate worth the name (HLS sized one 62k-LUT unit at
64 LUT, its stub's): `solve` refuses it without a measured area in `--areas` (a routed
link's `tasks.json`, or the unit's out-of-context synthesis). So it does, task by task, for
any task without a routed area whose HLS estimate is the size of a stub (under 256 LUT and
256 FF, no RAM or DSP: custom RTL substituted at pack without a `templates_info.json`
entry); for an HLS module that really is that small (a merger, a broadcaster on a first
solve with no routed link), `--hls-area MODULE` accepts HLS's estimate for all its
instances. Every task left on HLS's estimate is named in the warnings. The solver prices wires, not
latency: a unit and the memory task it sends requests to can land two SLRs apart, each
round trip then crossing four relay stations; `floorplan.json` lists such
`round_trips` and `--group A,B` keeps two tasks in one region: for a unit with a
request/response loop to its memory task, `--group UNIT,MEMTASK` is the expected choice
unless the unit keeps enough requests in flight to hide four relay stations. The summary
and `floorplan.json` (`boundary_wires`) give the FIFO data wires on each SLR boundary,
to compare with the boundary's SLL capacity. The answer moves with small changes of the
areas: solve again after any change (it takes seconds). A task whose design changed since
the routed link has neither a right routed area nor a right HLS estimate: give it its
out-of-context synthesis in `--areas`. AutoBridge's log line
"Failed to balance reconvergent paths" (no latency balancing done) is copied into the
`warnings`, as are tasks on HLS's estimate when `--areas` was given, `--areas` entries
named like a task that match none, and tasks of zero area. The platform model must be of
the shell the link will use (`--shell`, else a `platform=` line of the connectivity file).
It writes `floorplan.json` (task -> SLR, each FIFO's SLR distance, the round trips, the
predicted use of each SLR, the shell, and the path and sha256 of the graph, platform
model, areas and connectivity it was solved from) beside AutoBridge's own files, after
removing any earlier `floorplan.json` there: a failed solve leaves none.

A solve is not deterministic: the solver's optimum is not unique, and two solves of the
same inputs kept every task in the same SLR with the same crossings but split the halves
differently. A design that must be rebuilt identically should commit its solved
`floorplan.json` and apply that one rather than solve again.

**apply** copies the TAPA work directory, rewrites the copy's top level and adds the three
helper modules (`floorplan/rtl/`: `asp_fp_reg_stage`, `asp_fp_rst_stage`,
`asp_fp_ctrl_local`, each with a golden model and a bench) to its `hdl/`; it writes
`asp_floorplan/preplace.tcl`, `report.json` and the original top (`<top>.orig.v`, to diff)
into the copy. The source directory is not changed, and the copy is built in a temporary
directory moved into place only when complete: a failure leaves nothing. The floorplan
must be solve's for this design: its `top` is the work directory's, its recorded
`graph.json` digest is this one's, and the platform model and connectivity given are the
ones it was solved with; for the platform model that is the part solve and apply read
(part, shell, clock-region capacities, memory map, region pblocks), so a later
`asp fit link --write-region` into the same file does not refuse it. A floorplan written by
hand for a small design's functional check says `"hand_written": true` and has only its
`top` checked; apply prints a WARNING line and records it in `report.json`. `--out`
inside the work directory is refused. A custom-RTL task outside the
control SLR is refused unless `--ctrl-hs MODULE` says its handshake is the one
`asp_fp_ctrl_local` drives (below, Limits); a detached task outside it is refused with
that reason. Every `keep_hierarchy` the rewrite meant to write is checked in the result.
The kernel's cell in the link comes from the `nk=` line of the connectivity
(`level0_i/ulp/<instance>/inst`; v++'s `<kernel>_1` when the line names no instance);
`--cell` names another. apply prints the pre-link checklist below.

## The five rules

Each rule removes a failure seen in a link of that kernel; each is a behaviour of the
command with a test of its own (`tests/test_floorplan_solve.py`,
`tests/test_floorplan_apply.py`).

| # | Rule | Where | What breaks without it |
|---|---|---|---|
| 1 | Keep DDR controllers out of crowded SLRs when HBM will do: the link does not scale a platform DDR controller's clock | `solve` names each DDR port whose controller's SLR the floorplan fills above 85 % of its **slices** (CLB occupancy, kernel and platform; `floorplan.json` `warnings`), predicted from the LUT share by a ratio measured on a routed link (`--occupancy-from`, below); without a calibration the LUT share is the occupancy's lower bound and the check says that occupancy is not known. `--max-occupancy SLR=FRAC` caps an SLR in the solver | the link writes no `.xclbin` when the controller's SLR is above 85 to 90 % CLB use |
| 2 | Floorplan at SLR level, and pin every task with a memory port to its memory's SLR | `solve`: SLR level by default; half-SLR slots only when asked (`--slots half`, below), with the FIFO wires crossing each SLR boundary in each half reported and warned of; memory tasks always pre-assigned | half-SLR pblocks made the local SLL demand exceed what the region offers and the design unroutable; an AXI master across an SLR is an unpipelined crossing |
| 3 | Keep each task's hierarchy; control block, kernel FSM and AXI crossbars in the control SLR; every start/done and scalar into another SLR through one register per SLR crossed and a local start/done controller beside the task | `apply`: `keep_hierarchy` on `control_s_axi_U`, `__tapa_fsm_unit`, every task, relay station and async_mmap adapter; `asp_fp_reg_stage` chains and `asp_fp_ctrl_local`, each pinned | synthesis moved carry logic of an SLR2 task into the SLR0 control block: paths crossing 0 -> 2 -> 0 -> 2 -> 0 in one cycle |
| 4 | One registered reset per SLR, wired to every task, FIFO, relay station and adapter; intra-SLR FIFOs pinned in their SLR | `apply`: `asp_fp_rst_stage` per SLR (an SLR two away is fed from the one between), the kernel FSM on the raw reset (`--reset-tree slr`, the default: the recipe linked and run on the card; apply warns when one SLR's register would drive more than 64 instances). `--reset-tree task` (linked and run on the card, links 2 and 3: failing reset endpoints 294 to 60, card output byte for byte equal, CLB use 7 to 13 points higher in SLR0 and SLR1) adds one register per task, fed from its SLR's and pinned with it (`keep_hierarchy`, no `dont_touch`, so phys_opt may replicate it), an async_mmap adapter on its task's, and the kernel FSM behind two registers so no start reaches a task still in reset; an instance left on the raw `ap_rst_n` or `ap_rst_n_inv` other than the control block, the FSM and the crossbars beside them is an error (`--allow-raw-reset NAME`) | the platform's reset block fanning out to every die held the worst paths |
| 5 | Every FIFO between SLRs a relay station of `1 + 2 * distance` levels, its first stage pinned in the producer's SLR, its last in the consumer's, the stage between in each SLR crossed | `apply` (the measured level count only); the Tcl pins `inst[i].unit` of each relay station, else its primitives, and stops if neither is found | the last stage has a combinational handshake with the consumer: left free, Vivado put it in the producer's SLR, a round trip between SLRs in one cycle |

**Rule 1 is about slices, not LUTs.** Slices fill faster than LUT
positions: control sets, FIFO shift registers and pinned relay stages spread logic over
more slices than its LUTs need. Link 1 held 68.5 % of SLR0's LUT positions
in 94.6 % of its slices, and the platform's DDR[0] controller clock (which v++ cannot
scale) failed by 0.565 ns, so no `.xclbin`; solve had predicted SLR0 at 32 % of the free
LUT and warned of nothing. Its predicted kernel LUTs were also low: 111,216 against
170,306 routed in SLR0 (out-of-context areas, without the relay stations and helpers).

- `asp floorplan solve --occupancy-from <asp fit link output of a routed link>
  --calibration-floorplan <the floorplan.json that link was built from>` (both needed)
  measures, per SLR, the link's slices used over its slices and divides by the LUT share
  that floorplan predicted for the SLR (its `use.<slr>.of_sites.LUT`: predicted task LUTs
  plus the platform model's LUTs, over the model's sites). That one factor, in the
  solver's own units, carries what the prediction leaves out: the kernel's growth (relay
  stations, helpers), the platform logic the model does not hold (the link's HBM subsystem
  with its masters, DDR controllers, the static shell) and the packing. The calibration
  floorplan therefore predicts its own link: link 1's floorplan against link 1 gives SLR0 0.946 and
  SLR1 0.560 (measured 0.946 and 0.560), factors 2.47 and 1.83; an SLR predicted under
  20 % in the calibration (SLR2 there: 0.024) takes the factor pooled over the others
  (2.19), so its estimate is rough (0.05 against 0.17 measured). The predicted occupancy of
  a solve is factor x its LUT share, capped at 1.
- The factor is of that link's design, platform model and memory binding: the first link
  of a design measures it, and a later solve of the same design uses it. A calibration
  floorplan solved with another platform model is warned of. `floorplan.json` records the
  calibration (`occupancy_calibration`) and each SLR's `occupancy`.
- An earlier version measured the LUT share over every
  slice and every LUT of the link's SLR (static region and the link's whole platform
  included) and applied it to the solver's dynamic-region share with the model's much
  smaller platform LUTs: link 1's floorplan's SLR0 came out at 66 % (53 % with the ratio alone) with no
  warning, against 94.6 % measured, and the numbers this page gave (95 %, 77 %, a growth
  of 1.53) were in the calibration's units, not what solve computed.
- `--max-occupancy SLR=FRAC` (for example `0=0.8` for the SLR of a DDR controller)
  lowers that SLR's LUT capacity in the solver so that AutoBridge's `--max-area` share of
  it keeps the predicted occupancy at the cap (calibrated from link 1 and its floorplan, a cap of
  0.8 admits 88,666 predicted kernel LUT in SLR0, where link 1's 111,216 routed at 94.6 %);
  a solve that still exceeds it (tasks pinned there by their memory ports) is warned of,
  and a cap below what the platform alone puts in the SLR is refused naming it.

## Half-SLR slots (`--slots half`)

Whole SLRs hide what a slot holds. On link A (300 MHz met), SLR0 averaged
73 % of its slices, but its halves were far apart. The halves split each SLR at the
middle clock-region column; the platform's static region is in column X7 and the HBM
logic along SLR0's bottom (`asp fit link`'s `phys_regions.tsv`, summed per half):

| Half | Slices used | Kernel LUT | Platform LUT |
|---|---|---|---|
| SLR0 left | 57 % | 30k | 35k |
| SLR0 right | 90 % | 56k | 59k |
| SLR1 left | 36 % | 62k | 0 |
| SLR1 right | 49 % | 25k | 69k |
| SLR2 left | 30 % | 56k | 0 |
| SLR2 right | 53 % | 56k | 30k |

- `solve --slots half` hands AutoBridge its own eight-way partition (each SLR's left and
  right halves).
  - Rule 2 holds per SLR. On a U280, an HBM port's task is pinned to its port's half:
    ports 0 to 15 under SLR0's left half, 16 to 31 under its right (AutoBridge's own
    table). A DDR port's task gets the whole SLR.
  - `floorplan.json` gains `slot` (each task's half), `hops` per FIFO (slots crossed: an
    SLR crossing or a change of half each count one), `slot_use` per half, the grid, and
    `half_boundary_wires`.
  - A result in which AutoBridge fell back to whole SLRs (its eight-way partition failed)
    is refused by name.
- **`--balance`** (the default with halves) minimises the worst half's predicted
  occupancy, not only the wires between halves.
  - AutoBridge balances by itself only down to its lower area limit, and only against the
    kernel's share of what the platform leaves, so a half that holds platform logic can
    still end up worst.
  - solve therefore solves again with one occupancy cap on every half, each solve one ILP,
    bisecting between the first floorplan's worst half and the mean occupancy. It keeps
    the floorplan whose worst half is lowest, up to 8 solves (`floorplan.json`
    `balance`).
  - `--max-occupancy SLR0R=0.8` caps one half; `0=0.8` caps both halves of SLR0.
  - Each task's own area reaches AutoBridge. It keys a vertex's area by its `module`, so
    every instance of a module took the last one's area; each vertex's module is now its
    instance.
  - **Choosing between floorplans:**
    1. Occupancy first, as a hard line: a slot over 85 % loses to any floorplan without
       one, and one over 100 % to any that fits.
    2. Among the rest, the lower worst crossing share wins.
    3. Then the lower worst slot.
  - An earlier score let a crossing target set in nominal units (35 %) outrank
    occupancy, and kept SLR0 at 97-99 % to save wires.
  - The first solve is capped at 100 % in every half, and an SLR cap (`0=0.8`) holds in
    every solve.
- **`--whole-slr N`** (with `--slots half`): SLR N stays one slot, with halves elsewhere.
  It is meant for SLR0 under the memory side, the configuration a whole-SLR link (link A)
  met 300 MHz with: Vivado is free inside it.
  - Its tasks' half (AutoBridge's internal split) is dropped, and HBM port tasks go to the
    whole SLR.
  - Its occupancy is the SLR-level form of the half model.
  - A FIFO it produces into a half counts in that half on the boundary next to the
    consumer: apply pins the relay's last stage there, so the wires land in that half's
    Laguna columns (`floorplan.json` `whole_arrivals`, per boundary half; solve prints
    them in the per-half line). A boundary further from the consumer (SLR0 to SLR2L: 0|1,
    with the middle stage free in SLR1) counts against the whole boundary, both halves'
    usable Laguna. An earlier version counted every crossing from the whole slot
    there, so 16 weight streams (4,128 wires) ending in SLR1L showed in neither half.
  - `apply` pins its tasks to the SLR's own dynamic-region pblock, and the middle stage of a
    relay passing through it there too (an earlier version held the stage to
    one half of it, a half pblock made for it, although solve treats the SLR as one slot;
    reachable with `--whole-slr 1`).
  - A pin into one of its halves, alone or in a set, is refused: the SLR is one slot.
  - solve names any half that AutoBridge's internal split filled to its capacity there,
    since the split rather than the SLR may have shaped the floorplan. An earlier
    rule kept a half at 100 % for its low crossings. A failed first solve no longer ends
    the search.
  - Caps bind (with or without halves). AutoBridge raises its own area limit
    without failing when the tasks fill more of the device than the limit allows, so a
    capped slot took more than its cap: a cap of 46 % gave a half at 60 % on link
    A's design.
  - With a cap or the balance search, the area limit therefore goes into the device
    (every capacity times `--max-area`) and AutoBridge runs at a limit of 1.0. A solve in
    which it still has to raise the limit fails as not fitting; in the balance search, as
    a cap too low.
- **Occupancy calibration per half:** `--occupancy-from` with `--slots half` reads the
  link's clock regions per half, all counted in LUT sites (`lut_bels`, the unit of the
  task areas). A half is predicted at `(platform + kernel_lut * slices_per_lut) / slices`:
  - `platform` (the floor): the slices the link used there that hold no kernel cell: the
    static region, the HBM subsystem and the platform's logic, as the link placed them.
    Nothing of the kernel is in it, so nothing of one design is reused for another.
  - `kernel_lut` of a new floorplan: its tasks' areas plus the design's own non-task logic,
    from link A's routed cell census:
    - an `async_mmap` adapter is 1,107 LUT, or 1,979 if `--rw-ports` names its module
      read-write (graph.json does not say);
    - a FIFO is about half a LUT a bit at depth 16 or less, one LUT a bit per 32 entries
      above that (Vivado's trimming makes this about 11 % high);
    - every FIFO between slots is a relay station of depth + 2 x LEVEL + 4, a left-right
      crossing inside an SLR included.
  - The same quantity is what a cap admits. In half mode AutoBridge gets FIFOs at depth 0
    (so it charges none of its own) and each task's non-task share in its vertex area.
    Relay stations are added after placement.
  - `slices_per_lut` is the calibration kernel's slices per LUT site there.
  - Not clipped at 100 %: a half over it scores as unplaceable. In every mode (the
    balance or `--no-balance`, halves or whole SLRs) solve warns of a slot above 85 % and
    refuses one above 100 %: it writes `floorplan-over-full.json` instead of
    `floorplan.json`, unless `--allow-over-full` (then recorded: `allow_over_full`,
    `over_full_slot`).
  - **Slices shared by kernel and platform.** The floor is `used - kernel_slices`, and
    `kernel_slices` counts slices that also hold platform cells. On link A: SLR0L 1,937,
    SLR0R 4,006 (14.6 % of the half), SLR2R 1,101, the other halves under 120
    (`shared_slices` in the calibration).
    - The model is exact at the calibration link's kernel size. Taking the shared slices
      as proportional to the kernel, a kernel of `K` LUT against the link's `K_cal`
      predicts `shared x (1 - K/K_cal) / slices` too low (too high above `K_cal`). solve
      names a slot where that passes 2 points.
    - SLR0 as one slot (`--whole-slr 0`): 5,943 shared slices over its 54,960, so at most
      10.8 points low with no kernel there. At the SLR0 of our 1B-parameter decode kernel's floorplans (about 99k kernel and
      non-task LUT against link A's 103.6k LUT sites) it is about 0.4 points.
  - **HBM masters.** The HBM subsystem in the floor scales with the masters: 1.8k LUT a
    master, link A's routed `hmss` averaged over its 32 masters, taken as proportional
    with no fixed part. When the design's count differs from the calibration link's (read
    from its floorplan's connectivity), solve moves the HBM SLR's floor by that many
    masters at that SLR's kernel slices per LUT, split between its halves by their floors,
    and says so (`occupancy_calibration.master_correction`). One link corroborates it:
    link B (12 masters) had SLR0's floor 7.0k slices below link A's, against 7.1k
    predicted (20 x 1.8k x 0.197).
  - The design's own non-task logic (`nontask`, above) has not been compared with a
    routed link's yet: its per-bit costs and adapters come from link A's
    cells. FIFOs deep enough to become BRAM (depth 128 or more) are priced as SRL, up to
    9 LUT a bit, an over-count.
  - **Out of sample:** link B, predicted from link A with its own routed task
    areas:

    | | Predicted | With the master correction | Measured |
    |---|---|---|---|
    | SLR0 | 55.1 % | 42.2 % | 43.8 % |
    | SLR1 | 66.3 % | 66.3 % | 68.3 % |
    | SLR2 | 67.9 % | 67.9 % | 58.1 % |

    - Link B packed its SLR2 about 13 % denser than link A's, and its kernel was 6 % under
      the prediction there.
    - Per half, measured on the two links (`asp fit link`, slices used over slices):

      | Half | Link A (met 300 MHz) | Link B (missed 300 MHz) |
      |---|---|---|
      | SLR0L | 56.7 % (35k kernel LUT sites) | 57.7 % (53k) |
      | SLR0R | 90.4 % (68k) | 29.8 % (under 0.1k) |
      | SLR1L | 36.1 % (56k) | **83.0 % (131k)** |
      | SLR1R | 49.4 % (22k) | 53.4 % (24k) |
      | SLR2L | 29.9 % (42k) | 45.8 % (69k) |
      | SLR2R | 53.2 % (43k) | 70.5 % (80k) |

      Link B's SLR1L, its most occupied half, held 131k kernel LUT sites at 83 %; its
      left half's SLR0|1 Laguna columns were the ones its timing failed on.
    - Link B as a calibration (its floor moved for 20 more HBM masters) predicts the 1B-parameter
      kernel's floorplans within 8 points of link A's model in every half.
    - **The error band is about ±10 points per SLR.** Rank floorplans with it; do not read
      a go/no-go off a few points.
  - Earlier forms of the model, replaced: a ratio on the platform model's LUT share; a multiplier
    on LUT cells; a floor holding link A's whole non-task logic, charged again by
    AutoBridge's FIFO areas.
  - Without a calibration a half shows its LUT share.
  - solve prints every half's tasks, kernel and platform LUTs and predicted occupancy, and
    the worst half.
- **Pins:** `--pin [NAME:]TASKS=SLOTS` fixes tasks (instance names or globs) to one slot
  (`SLR1`, `SLR1L`) or to a set (`SLR1|SLR2`).
  - One slot uses AutoBridge's own pre-assignment. A set is a constraint our driver adds:
    every other slot is forbidden.
  - Refused: a task with a memory port (rule 2 places it), a task pinned twice, pinned
    tasks that alone overfill a slot or break its cap, and a half of a `--whole-slr` SLR.
  - Recorded in `floorplan.json` `pins`.
  - On AutoBridge's side: when its eight-way partition fails with pre-assignments present,
    its fallback asserts. That run fails; the balance search goes on.
- **SLR crossings per half.** A wire between SLRs crosses in its half's Laguna columns
  only (1,440 SLL wires each, two per clock-region column).
  - On the U280 shell the kernel can use clock-region columns X1-X4 in practice
    (links A and B). X5-X7 carry the static shell, at 100-215 % in
    both links, and X0 went unused in both.
  - So a left half offers 6 Laguna columns (8,640 wires) and a right half about 3
    (4,320), not AutoBridge's 8 and 5 (11,520 / 7,200). Other parts keep AutoBridge's
    count.
  - solve sums the FIFO wires per SLR boundary and half (`half_boundary_wires`). Both it
    and apply's relay pins assume a wire crosses the SLRs in its producer's half and changes
    half in the consumer's SLR (from a whole-SLR slot: in the consumer's half, above). That is a fixed convention, not AutoBridge's own route
    (`edges[*].path`), which may differ.
  - Provisional, from two links: link A met 300 MHz and link B missed it.
    - **An aggregate share does not separate them:** 29 % and 30 % of SLR0|1's 23,040
      wires in FIFO data.
    - **The bundle at one task does:** the FIFO wires crossing a boundary with one end at a
      task. Link A had at most 462; link B had 772 to 1,321 (`d_qkv`, `p_wr`, `K_demux`,
      `d_swiglu`, `d_had`). A clock-region column offers 2,880, and a task's bundle uses
      the Laguna next to it.
    - So solve reports each boundary's widest bundles, and warns above 600 at one task.
    - It also warns when a half carries more than 55 % of its usable columns in FIFO
      wires, which is link A's level: 52 % of SLR0|1's usable 12,960 (6,729 wires), with
      router demand averaging 57-60 % per half. Link B missed at a similar total
      (53 %), so this level only marks where evidence ends; the bundle check is the
      discriminator.
    - It warns, too, when a pin group's tasks cross one half's boundary with more than
      55 % of that half's usable Laguna columns.
  - Not yet refined with link B's per-column SLL use.
  - An earlier link with half-SLR pblocks, whose wide streams crossed in a few
    right-hand columns, did not route.
- **`apply` on a floorplan of halves:**
  - A FIFO between halves becomes a relay station like one between SLRs: `1 + 2 * slots
    crossed` levels, its stages pinned along the slots, along the SLRs in the producer's
    half, then across. A left-right crossing inside an SLR has not been measured; it is
    pipelined as AutoBridge pipelines it.
  - Tasks, FIFOs, adapters and relay stages are pinned to their half's pblock. The reset
    tree, control pipeline and helpers stay with their SLR's.
  - Each half's pblock (`asp_fp_SLR<n>L` / `R`) is made by the pre-place Tcl as a child of
    the SLR's `pblock_dynamic_SLR<n>`. It holds exactly the parent's own sites
    (`get_sites -of_objects` the parent) in the half's clock regions, one range per site
    type, column and run of rows, so it is a subset of the parent by construction.
  - That query returns no Laguna site. The half also takes the Laguna of each of its clock
    regions that the parent covers by a `CLOCKREGION` range, and the parent's explicit
    `LAGUNA_*` ranges clipped. Without them a relay stage pinned in a half could not be an
    SLR crossing's Laguna register; in an earlier version the left halves held none.
  - An earlier form clipped the parent's clock-region ranges by number, and a clock-region
    range takes every site of its regions: 420 to 960 slices a half more than the parent
    holds, in Vivado on link A's routed checkpoint.
  - The Vivado log prints `ASP_FLOORPLAN_SLOT <name>: <n> ranges, <m> sites` per half.
  - A task's own local control and reset register go with it to its half.
- BRAM, DSP and URAM per half are limited only by AutoBridge, at `--max-area` of what the
  platform model leaves. `--max-occupancy` lowers LUT only.
- **Not yet expressible:**
  - Which Laguna columns inside a half a bundle uses: Vivado chooses. `--pin` can only
    split groups between halves, so their crossings land under different halves.
  - Keeping a dense task out of the clock-region row next to a boundary. This would need
    a sub-pblock of a half without that row, offered as a pin target such as
    `SLR1L-inner`, with its own capacity in the solve.
  - Placing a crossing's register stage in the Laguna TX/RX flops. The half pblocks now
    hold the Laguna sites, but nothing asks Vivado to use them: the relay's crossing
    registers would need `USER_SLL_REG` (link B used none).
- Not yet linked. The checklist says so; read the first link's per-half congestion with
  `asp fit link` before relying on it.

## Calibration per (board, shell)

A calibration is of a (board, shell) and of the memory ports the link bound: the platform's
logic grows with the number of AXI masters (the HBM subsystem is larger for a link with
more `sp=` lines). Calibrate again for another shell version (the 2022.1 U280 shell's HBM
subsystem takes about 33k LUT of SLR0 that AutoBridge's built-in U280 table does not know),
and from a link with the same memory port set when the design binds more ports than the
calibrated link did; a model from a link with fewer masters overstates the HBM SLR's free
capacity. With `--slots half` the floor is moved for the design's own master count (the
occupancy calibration per half, above). The U280 model in the package (`flow/data/fit_u280_region.json`, its clock
regions) is of a link with 22 HBM ports.

| Board, shell | From | Free LUT SLR0 / SLR1 / SLR2 | Notes |
|---|---|---|---|
| U280, `xilinx_u280_gen3x16_xdma_1_202211_1` | the recipe's own scripts reading one routed link (LUT of the HBM subsystem estimated from its flip-flops, with ratios of that link) | 347,260 / 348,938 / 366,902 | HBM in SLR0, DDR[0] SLR0, DDR[1] SLR1 (`flow/data/fit_u280_region.json` holds the memory map; its source is recorded there) |
| U280, `xilinx_u280_gen3x16_xdma_1_202211_1` | `asp floorplan calibrate` of the same routed checkpoint, 2026-11-25 (the platform's LUT counted in positions taken; about 7 minutes, 15.8 GB peak) | 345,382 / 350,955 / 365,974 | the same sites (379,920 / 351,360 / 374,880 LUT); the platform's LUT positions 34,538 / 405 / 8,906 against the scripts' estimates 32,660 / 2,422 / 7,978; its LUT cells 55,073 / 446 / 10,834 (counting cells instead of positions would leave 6 % less in SLR0); BRAM18 sites 1,200 / 1,152 / 1,200 by site name, the scripts' 1,202 / 1,196 / 1,200; FF, URAM and DSP within 0.05 % |

The two U280 rows differ by up to 0.6 % per SLR (0.07 % in all): the scripts
estimated the platform's LUT from its flip-flops, the command counts the positions its
cells take. The second row's model ships with the package: the clock regions of
`flow/data/fit_u280_region.json`, keyed on part and shell, beside the region `asp fit`
confines to; `solve --platform` takes that file directly for this shell. Other
calibrations are run outputs and stay with the study or on the data drive. A row for
another board is added here when someone calibrates it.

## Before a floorplanned link

A link takes hours; these are checked before it starts (`apply` prints the list):

1. **The functional check (required).** The rewrite changes control, reset timing and
   every crossing FIFO, and a link cannot show a wrong answer. Apply the same kind of
   floorplan to a small TAPA design of the kernel's own units (a hand-written floorplan,
   `"format": "agentsparse-floorplan/1", "top": ..., "hand_written": true, "slr": {...}`,
   with tasks in every SLR and crossings of one and two SLRs), and simulate it before and
   after `apply` with the same stimulus, jobs started back to back and the output stalled:
   the outputs must be identical. `tests/test_floorplan_function.py` does exactly this on
   a generated design (`tests/data/floorplan/gen.py`, `sim/`) and is the form to copy.
   Then a Verilator elaboration of the full rewritten top over stubs of its HLS tasks
   (`tests/test_floorplan_apply.py`, the last test, shows the form). The same check against
   TAPA's own code is `tests/test_floorplan_tapa.py` (opt-in: two small kernels compiled by
   the real `tapa` with Vitis HLS, `tests/data/floorplan/tapa_real/build.py`, simulated with
   TAPA's top, FSM, control block, FIFOs, relay stations and async_mmap, before and after
   apply with each reset tree, through a power-up reset with a late start, a start right
   after release, back-to-back and auto-restarted jobs and a mid-run reset; output words,
   AXI addresses and the starts each task accepts must equal the original's).
2. After `tapa pack`: `asp floorplan check WORK_FP X.xo` (the `.xo` holds the rewritten
   top, by sha256, and the three `asp_fp_*.sv` files as apply wrote them; exit 2 with the
   reason otherwise: the original top, a top a later `tapa synth` regenerated, a missing
   helper).
3. At the placer, the link's Vivado log has `ASP_FLOORPLAN_DONE <n> of <n> patterns`
   (the Tcl stops the link otherwise).
4. `floorplan.json` came from a solve that exited 0 on these inputs (apply checked the
   digests it was given); the platform model was written from one checkpoint of this
   shell.
5. The kernel's cell path is the compute unit's (from the `nk=` line, or `--cell`).
6. Only the measured defaults: control SLR 0, relay levels `1 + 2 * distance`, SLR-level
   regions. They are the only ones the command offers.

## Triage after the first link

Read the top failing paths of the routed timing summary
(`impl_1_*_timing_summary_routed.rpt`), or `asp fit link <routed .dcp>`'s failing-endpoint
table (seconds; no Vivado once read):

| What the worst paths show | Cause | Remedy |
|---|---|---|
| route above 90 % of the delay, SLR crossings back and forth (0 -> 2 -> 0) | a task's logic merged into the control block, or an unpipelined scalar or start/done wire | rule 3: kept hierarchy, the control pipeline (apply does both; check `report.json` `kept`) |
| source in the platform's reset block (`proc_sys_reset_kernel_slr0`) | the raw reset fans out to FIFOs and tasks in other SLRs | rule 4 (apply's reset tree; `raw_reset_kept` lists what is left on the raw reset) |
| source and destination a relay station's last stage in the producer's SLR, through the consumer in another | the relay stages are not pinned | rule 5 (apply's Tcl; its `ASP_FLOORPLAN_DONE` line in the Vivado log) |
| `Route 35-7` unroutable carry pin next to a constrained task | an unconstrained control or crossbar block beside it | rule 3: control block, FSM and crossbars in the control SLR |
| `Route 35-3311` local SLL demand above 120 % | pblocks too narrow | rule 2: whole-SLR regions, or with `--slots half` the wide streams' ends in one half (solve's `half_boundary_wires` warning) |
| failing reset/set endpoints fed by one register of very wide fan-out (an `asp_fp_rst_stage_slr<n>`, the kernel's widest net) | one reset flop per SLR for every task (the linked recipe) | `--reset-tree task` gives each task its own reset register (`asp_fp_rst_<task>`); linked and run on the card (link 3): read `report_high_fanout_nets` after `phys_opt_design`; it packs slices more loosely, so next to a DDR controller check rule 1 again |
| a platform DDR controller's clock fails (`VPL 101-2`, unscalable system clock), paths mostly route, the controller's SLR above 85 % of its slices | rule 1 (slices, not LUTs) | bind the port to HBM, or solve again with `--occupancy-from` this link, `--calibration-floorplan` its floorplan and `--max-occupancy <slr>=0.8` |
| intra-task paths, logic above 35 % of the delay, no SLR crossing | the floorplan has done its part | the task's own pipelining (HLS or RTL), or an implementation strategy |

## Without TAPA

`apply` reads TAPA's generated top and nothing else; it refuses another work directory.
A design without TAPA gets `calibrate` and `solve` and does the rewrite by hand:

1. Write the task graph as a file and pass it with `--graph` (calibrate's `tasks.json`
   names the routed area of each instance under the kernel cell, `--areas` applies it):

   ```json
   {"format": "agentsparse-taskgraph/1", "top": "kernel",
    "tasks": {"load_0": {"module": "load",
                         "area": {"LUT": 900, "FF": 1200, "BRAM": 2, "URAM": 0, "DSP": 0},
                         "ports": [{"name": "src", "width": 512}]}},
    "fifos": {"a": {"from": "load_0", "to": "comp_0", "width": 65, "depth": 2}}}
   ```

   `ports` are the task's memory-mapped arguments by their name in the connectivity file.
2. Every stream between SLRs: one register slice per SLR boundary (a skid buffer such as
   the library's `spill_register`, `asp lib show spill_register`), each stage in its own
   hierarchy and pinned into its SLR's pblock; the stage next to the consumer in the
   consumer's SLR.
3. Every task instance and the control block with `(* keep_hierarchy = "yes" *)`; the
   control block (AXI-lite, kernel FSM) and any crossbar in the control SLR.
4. One `asp_fp_rst_stage` per SLR (`agentsparse/floorplan/rtl/`, usable as is), each SLR's
   tasks and FIFOs reset from it; an SLR two away fed from the one between.
5. Start/done and static configuration into another SLR: an `asp_fp_reg_stage` per SLR
   crossed, and for an `ap_ctrl_hs` task an `asp_fp_ctrl_local` beside it (its header says
   the handshake); helper instances with `keep_hierarchy` and `dont_touch`.
6. The pre-place Tcl: `add_cells_to_pblock` of each SLR's cells into
   `pblock_dynamic_SLR<n>`; `asp floorplan apply` on any TAPA design shows the form.

## Limits

- `apply` is for TAPA work directories only (the layout of its generated top: `fifo`
  instances, `<task>__ap_start`, `<task>___<arg>__q0`, `control_s_axi_U`,
  `__tapa_fsm_unit`, `async_mmap` adapters). An instance kind it does not know that takes
  the raw reset stops it (rule 4).
- The platform model reads Alveo Vitis shells of UltraScale+ parts (`pblock_dynamic_SLR*`,
  `--regions` for other names). Versal needs another adapter (NoC, clock-region naming).
- Options nobody has linked with are not offered: a control SLR other than 0, other relay
  level counts, held-back capacity and extra pre-assignments. Half-SLR slots are offered
  (`--slots half`, above) and linked only with `--whole-slr 0` and without `--balance`.
- The predicted use of an SLR adds the tasks' routed (or HLS) areas to what the platform
  holds; the link's own placement differs (relay stations and helpers are not counted).
- `asp_fp_ctrl_local` assumes `ap_ctrl_hs`: the task raises `ap_ready` with or after the
  accepted start and `ap_done` for one cycle per job, has no `ap_continue`. A task in
  TAPA's detached form (`ap_done`, `ap_ready` and `ap_idle` unconnected; `ap_start` a
  level the FSM sets at the first start and holds until reset) needs no such block: its start goes through the stage registers to its SLR and nothing comes back
  (the stages have no reset: `ap_rst_n` must be held low for at least 2 cycles under the
  SLR tree and 3 under the task tree, or the old start is left in them; simulated in
  `tests/test_floorplan_reset.py`, and apply's checklist says so when it pipelined a
  detached task; XRT's and TAPA's own resets are far longer). Before, it was refused outside the control SLR: a missing feature, not
  a constraint of the detached form. It raises the task's `ap_ready` and `ap_done` toward the kernel FSM together,
  one cycle, when the task finishes, and `ap_idle` is the complement of that pulse: what
  the kernel FSM of the measured designs needed. HLS tasks are so; a custom-RTL task is
  taken on its author's word (`--ctrl-hs`); a design whose FSM reads `ap_idle` differently
  is not covered.
- The functional check is of a small design, not of the full rewritten top (its HLS
  tasks need the vendor's simulation libraries); see "Before a floorplanned link".
- Calibrate counts as the platform every placed cell not under the kernel cell, other
  compute units included; on a multi-CU checkpoint the other CUs reduce the capacity.
- FIFO widths are read from the generated top's `fifo` instances (`.DATA_WIDTH(...)`); a
  change of TAPA's layout is a clear error, not a wrong width.
- A scalar wired to several ports of one task (an `async_mmap` argument's offset reaches
  `<arg>_read_addr_offset` and `<arg>_write_addr_offset`) goes through one stage chain
  (an earlier version made two chains of one name, so the rewritten top of a memory task outside the
  control SLR did not elaborate; one of our links moved `stat` to DDR[0] to avoid it).
- Not yet in the framework: out-of-context areas of each task for `--areas` (our
  decode kernel's scripts ran Vivado OOC on TAPA's `work/hdl`: `kv_mem` 1,030 LUT against HLS's
  4,308); an OOC area still misses what the link adds (relay stations, helpers, looser
  packing), which `--calibration-floorplan` measures afterwards.
- What is verified, and how, is in the package's tests and the status table at the top.
