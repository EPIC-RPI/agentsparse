# Floorplanning a multi-SLR dataflow kernel on the U280: what the links taught

The framework's floorplanner, `asp floorplan`, wraps an open recipe: AutoBridge with the
open CBC solver assigns the tasks of a TAPA graph to SLRs, and a rewrite of the generated
top pipelines every crossing and pins every cell to its SLR. How to run it, its five rules,
its calibration and its triage table are in [`docs/floorplan.md`](../floorplan.md), and the
agent skill `slr-floorplan` drives it. This page does not repeat them. It tells what the
links of our own decode kernel showed: which of the failures were the floorplan's, which
were not, and what we would do first next time.

All numbers below are from routed links (tier *link*) of our kernel on one U280 with the
`xilinx_u280_gen3x16_xdma_1_202211_1` shell and Vivado 2023.2.2, unless marked *card*
(a run on the U280) or *out of context* (a module synthesised alone). Each link was run
once.

## Where the recipe came from

The five rules were worked out on links of a large third-party TAPA decode kernel on the
same card. Each rule removes a failure seen there: tasks' logic merged into the control
block, the platform's reset fanned out to every die, a relay station's last stage left in
the producer's SLR, a DDR controller in a crowded SLR. The rules then went into the
framework as a command with a test per rule. The links reported here are of our own kernel,
built later with that command.

## The links, in order

| Link | What it was | Result |
|---|---|---|
| 1 | memory side of the kernel with stand-ins for compute: 24 weight ports on HBM, six small masters on DDR[0], whole-SLR floorplan, one reset register per SLR | kernel clock -0.565 ns; the platform's DDR[0] controller clock also failed, which `v++` cannot scale, so **no bitstream**; SLR0 at 94.6 % of its slices but only 68.4 % of its LUTs |
| 2, 3 | the same with every master on HBM (37, then 33 masters) | refused by `v++` in the block design: a kernel gets at most **32 HBM masters** on this shell, and a master sharing a pseudo-channel still takes a port |
| 4 | 22 weight ports, one embedding reader, one status writer and 8 K/V ports: exactly 32 HBM masters, no DDR; a reset register per task; SLR0 emptied to 58k LUT of tasks | **300 MHz met** (WNS 0.000 ns, 0 failing of 1,317,243 endpoints); ran correctly on the card |
| toy | a small configuration of the full kernel, 12 HBM masters, whole-SLR floorplan | routed at -1.95 ns, scaled to 189 MHz; the bitstream works on the card |
| 1B (four links, five bitstreams) | the full 1B kernel: SLR0 one region holding the memory side, as in link 4; SLR1 and SLR2 split into halves | 262.6 to 299.8 MHz scaled clock; all ran bit-exact on the card ([timing closure](timing-closure.md)) |

## What the floorplan fixed, and what it did not

- **Crossings stopped being the problem.** In link 1 about 1 % of the failing endpoints
  crossed an SLR; in the toy link, 97 of 53,256; in the second 1B link, 80 of 1,744. With
  relay stations pinned on both sides, the paths that fail are local.
- **Density of SLR0 was the problem.** All 32 HBM ports, the platform's HBM subsystem
  (about 57k LUT) and every memory adapter sit in SLR0. In link 1 SLR0 reached 94.6 % of
  its slices; with the compute moved up, link 4 held SLR0 at 73.5 % and met 300 MHz at zero
  margin.
- **A DDR master costs a bitstream, not a clock.** A link whose DDR controller sits in a
  crowded SLR writes no `.xclbin` at all: the controller's clock is fixed by the platform.
  Removing the DDR controller from link 4 also freed about 50k LUT of platform logic in
  SLR0. Our map now binds every master to HBM ([U280 memory](u280-hbm.md)).
- **One hot spot can sink a link.** The toy link failed in one task's neighbourhood in the
  first clock-region rows above the SLR0|1 boundary: 81 % of its failing endpoints ended in
  one half of SLR1, 46 % inside one task. The crossings fed the congestion; the dense tasks
  with wide clock-enable nets failed inside it.
- **The worst paths of link 1 started at the per-SLR reset register** (fan-out 12,374 over
  24 clock regions). Link 4, with a reset register per task (`--reset-tree task`), had no
  failing path; its second-worst path still started at an SLR reset stage that feeds FIFOs.

## What to budget before a link

- **Slices, not LUTs.** The ratio of slice occupancy to LUT use in SLR0 was 1.38 in link 1
  and 1.68 in link 4: it is not a constant, so the floorplanner calibrates it from a routed
  link of the same design.
- **What the link adds to the tasks.** Measured in LUT sites, the placed kernel in link 4
  was 1.79 times its tasks' out-of-context LUT in SLR0 (adapters, FIFOs, relay stations
  beside the memory tasks), 1.17 times in SLR1 and 1.01 times in SLR2. Counting LUT cells
  instead of sites had given 1.50, 1.31 and 1.34: too high for the compute SLRs, and that
  counting error had fed the reading that the 1B kernel did not fit.
- **Task areas from out-of-context runs.** The HLS tool's own estimate of the graph in link
  1 was 458k LUT; out-of-context synthesis of the same 91 instances gave 218k. Areas from
  HLS estimates would have spread the graph over three SLRs for no reason.
- **Usable crossing columns, not nominal ones.** At the SLR0|1 boundary the shell's static
  region takes the Laguna columns of clock-region columns X6-X7 and most of X5, and X0 went
  unused in both links whose crossing columns we read. A half-SLR region on the right of that boundary reaches only
  about three usable columns. Per-half crossing capacities first counted nominal wires
  (11,520 and 7,200 per half) rather than the usable columns (8,640 and 4,320), and every
  crossing share computed before the correction was wrong.
- **Spread wide bundles.** Of the 1B kernel's crossing wires at the SLR0|1 boundary, the 22
  weight streams (5,676 wires) are inherent. Low-rate traffic that had been declared as
  parallel full-width streams (about 2,900 wires) was packed or merged before the link.
- **Keep dense tasks off the boundary rows.** In the toy link the failing hot spot sat in
  the first two clock-region rows above the crossing columns; occupancy next to a boundary
  should be budgeted below the region's average, which a per-region model cannot see.

## What the model can and cannot predict

The occupancy model, fitted on one link, predicted another link with errors of -1.6, -2.0
and +9.8 points per region. Treat its table as a ranking with a band of about 10 points.
On the 1B kernel it predicted 71 to 79 % per region, and the links routed. A placer
congestion window at the highest level is not by itself a prediction of failure: link 4,
which met 300 MHz, showed the same level-7 window in SLR0 as the first 1B link.

## What we would do first next time

1. Bind every master to HBM and count masters against the shell's limit before the first
   link (on this shell: 32).
2. Calibrate from the first routed link of the design, in slices, with the design's own
   master count.
3. Take task areas from out-of-context synthesis, not from HLS estimates.
4. Solve, apply, and run the functional check of the rewritten top before linking
   ([`docs/floorplan.md`](../floorplan.md), "Before a floorplanned link").
5. After the link, class the failing endpoints (crossing, reset, inside a task, platform)
   before changing the floorplan; most of what remains after the recipe is inside tasks.

## Limits

- One board and one shell. The calibration and the 32-master limit are of
  `xilinx_u280_gen3x16_xdma_1_202211_1`; other boards and shells were not tested.
- One kernel family: a memory-side skeleton, a toy and the 1B decode kernel. Each link was
  run once; run-to-run variation of Vivado was not measured.
- The rule-1 threshold (85 % of slices) comes from the third-party kernel's links and was
  not calibrated further.
- Half-SLR regions were linked only above SLR0, with SLR0 as one region; a half-SLR split of
  SLR0 was not linked.
