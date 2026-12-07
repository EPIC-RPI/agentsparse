---
name: slr-floorplan
description: Floorplan a kernel that spans several SLRs of a multi-SLR Vitis platform with the open recipe (asp floorplan calibrate, solve, apply; AutoBridge and CBC, no licensed floorplanner) and triage the link that follows. Use when a link of a dataflow kernel (TAPA, or RTL with a task graph) larger than one SLR misses its clock with SLR crossings in its worst paths, or before linking such a kernel.
---

# Floorplanning across SLRs

A kernel larger than one die loses its clock in a link to crowding, unregistered SLR
crossings and one reset fanning out to every die. `asp floorplan` removes those causes the
same way every time; what is left after it is the tasks' own logic. The package's
`docs/floorplan.md` holds the commands' details, the measured effect, and the triage
table; this skill is the order of work and what to write down.

Linking is a human gate (AGENTS.md rule 6): run `v++` only when the brief or the task
authorizes it, through the host's slots (`asp slots run --kind link -- ...`).

## 1. Is it the case?

- The kernel is a dataflow of tasks and its area is more than one SLR's free capacity
  (on the U280's 2022.1 shell the platform leaves about 345k to 366k free LUT per SLR,
  the fewest in the HBM SLR: the shipped calibration, `flow/data/fit_u280_region.json`,
  `docs/floorplan.md`; calibrate measures it for yours).
- A routed link exists (any link of it, even a failing one): `asp fit link <routed .dcp>`
  shows `cross SLR` endpoints in the failing table and the footprint per clock region.
  A kernel that fits one SLR is `asp fit`'s case, not this one.

## 2. Calibrate once per (board, shell)

```bash
asp floorplan calibrate <impl_1>/level0_wrapper_routed.dcp --out <run dir>/cal \
    --memory "HBM=0,DDR[0]=0,DDR[1]=1"    # platforminfo -p <platform> gives the map
```

Any routed checkpoint of the same (board, shell) serves; the task areas it reports are of
the kernel in that checkpoint, so calibrate from a link of the design itself when one
exists. Keep `platform.json` with the study's run outputs (never in a tool repository).
Compare the per-SLR free LUT it prints with the row of `docs/floorplan.md` for the board;
a new board gets a row there.

## 3. Solve

```bash
asp floorplan solve --platform cal/platform.json --tapa <work dir> --areas cal/tasks.json \
    --connectivity <link.ini> --out <run dir>/fp_<n> [--shell <platform>]  # a new --out each time
```

Read the summary: tasks per SLR and their share of what the platform leaves (keep every
SLR under the 0.55 area limit; a failed solve means the tasks do not fit at that limit),
FIFOs between SLRs, and any rule-1 warning (a DDR controller in a crowded SLR: move that
buffer to a free HBM channel in the connectivity file if it fits, then solve again).
A custom-RTL task needs its measured area in `--areas` (solve refuses HLS's stub
estimate). A `round trip` line (a unit and its memory task in different SLRs) costs relay
latency on every request: if the unit keeps few requests in flight, solve again with
`--group UNIT,MEMTASK`. Without TAPA, write the task graph file (`docs/floorplan.md`,
"Without TAPA") and pass `--graph`.

## 4. Apply (TAPA) or rewrite by hand (others)

```bash
asp floorplan apply <work dir> --floorplan fp_<n>/floorplan.json --out <run dir>/work_fp \
    --platform cal/platform.json --connectivity <link.ini>
```

It prints the pack and link commands (pack the rewritten copy alone, under a host slot;
a later `tapa synth` would regenerate the top). A custom-RTL task outside the control SLR
is refused until you have read its handshake and declared it `--ctrl-hs MODULE`
(`ap_ctrl_hs`: ap_ready with or after the accepted start, ap_done one cycle per job).
Check `work_fp/asp_floorplan/report.json`:
`raw_reset_kept` holds only `control_s_axi_U`, `__tapa_fsm_unit` and the AXI crossbars; every task is in `tasks`; `relays` has a
relay station for each FIFO the summary counted between SLRs. An instance it refuses on
rule 4 is a kind it does not know: find what it is before allowing it
(`--allow-raw-reset`). Without TAPA, follow the six steps of "Without TAPA" in
`docs/floorplan.md`; the helper modules are in the package (`agentsparse/floorplan/rtl/`).

## 5. Before the link: the functional check and the checklist

apply prints a checklist; work through it before linking (`docs/floorplan.md`, "Before a
floorplanned link"). The functional check is required: apply a hand-written floorplan to a
small TAPA design of the kernel's own units, simulate before and after with the same
stimulus (back-to-back starts, a stalled output) and require identical outputs, in the
form of the package's `tests/test_floorplan_function.py`. Write the result in
`decisions.md`. A solve that exited non-zero leaves no `floorplan.json`; apply refuses a
floorplan of other inputs. After `tapa pack`, `asp floorplan check WORK_FP X.xo` must exit
0 before the link starts.

## 6. After the link: triage

First the link's Vivado log: `ASP_FLOORPLAN_DONE <n> cells` printed, no `asp floorplan
WARNING` lines. Then read the ten worst paths (`asp fit link <routed .dcp>`) and match
them to the triage table of `docs/floorplan.md`. A rule the paths say is missing is a tool
defect when apply claims to have done it: report it with the path, not a hand edit of the
rewritten top. Paths inside one task with no SLR crossing mean the floorplan has done its
part.

## Write down

In `decisions.md`, dated: the checkpoint calibrated from, the per-SLR free capacity, the
solve's per-SLR use, the link's achieved clock and worst paths before and after, and
which triage row the remaining paths fall in. A link is one implementation run: say so
beside every clock it gives, and do not compare two links closer than a few percent.
