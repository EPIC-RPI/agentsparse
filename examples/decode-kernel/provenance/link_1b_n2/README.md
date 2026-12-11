# Provenance of the bitstream on the card (link_1b_n2)

The provenance breakdown (`../README.md`: classes, rules, limits) re-run on the published
bitstream's link, `link_1b_n2` (dk_top.xclbin, sha256
`fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec`), 2026-12-02. The figure
quoted before (78.7 %) was measured on the first 1B bitstream (sha256 `2f111f50...`, 262.6 MHz),
a different netlist. A script run, not a record.

## How it was run

1. `provenance/dump_util.tcl` on the link's routed checkpoint
   (`_x/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_routed.dcp`, 669,775,902 bytes),
   opened read-only in Vivado 2023.2 (`vivado -mode batch -nojournal`, `nice -n 19`, eight
   cores, the working directory and log outside the link directory; nothing written back:
   no file of the link directory changed). About 8 minutes, peak about 15.6 GB.
2. `provenance/breakdown.py dump --work <TAPA work directory of the l1b compile> --xo <the
   link's kernel_fp.xo> --out routed_breakdown --label "routed, link_1b_n2 (sha256 fe78d8d2)"`
   (no vendor tool). Outputs: `routed_breakdown.md`, `routed_breakdown.json` here.

## Result beside the earlier figure

| | first 1B bitstream (2f111f50), routed | this bitstream (fe78d8d2), routed |
|---|---|---|
| kernel cell LUT | 413,802 | 415,841 |
| A: HLS logic from agent-written C++ | 137,418 (33.2 %) | 133,029 (32.0 %) |
| F: HLS operator and control templates | 26,377 (6.4 %) | 28,614 (6.9 %) |
| B: agent-written RTL units | 82,321 (19.9 %) | 85,254 (20.5 %) (attention unit 70,920, linear engine 14,334) |
| C1: floorplan-inserted control | 254 (0.1 %) | 259 (0.1 %) |
| C2: framework cell library inside the RTL units | 105,719 (25.5 %) | 108,211 (26.0 %) |
| D: TAPA templates (FIFOs, relay stations, memory adapters, control) | 57,406 (13.9 %) | 57,605 (13.9 %) |
| E: adopted open cells (pulp common_cells v1.40.0) | 4,307 (1.0 %) | 2,869 (0.7 %) |
| unassigned | 0 | 0 |
| **agent-written, A + B + C1 + C2** | **78.7 %** | **78.6 %** (326,753 of 415,841 LUT) |
| with F counted with its C++ | 85.1 % | 85.5 % (355,367 LUT) |
| G: platform, outside the kernel cell | 172,537 | 172,223 |

The kernel's FF, BRAM tiles and DSPs by class are in `routed_breakdown.md`.

## Limits of this run (beyond those of `../README.md`)

- **Routed, not the bitstream's own netlist.** The link ran a post-route
  `phys_opt_design -directive AggressiveExplore` after routing (WNS −0.093 → −0.002 ns) and wrote
  the bitstream from that netlist; v++ did not keep a checkpoint after that pass, so the
  routed checkpoint is the last one on disk. A post-route phys_opt replicates and resizes a
  small number of cells; the class shares are not expected to move by more than a fraction of
  a point, but that was not measured.
- **The task graph is the l1b compile's work directory** that the link's floorplan read (the
  HLS tasks are unchanged between the compile and the linked pin: `git diff` of `sim/`,
  `hw/seq/` and `kernel/` between the two commits is empty). It is regenerable, not committed.
- **One task's study is unnamed:** `K_seq_clk` (the free-running cycle counter beside the
  sequencer, this study's own C++, 11 LUT) has no study rule in `classes.toml` and shows as
  "?" in the by-study table; it is in class A either way.
- **What "agent-written" rests on** is unchanged: `../README.md`, "Limits" (the project's
  records and the project lead's statement, not per-line proof).
