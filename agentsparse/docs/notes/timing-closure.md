# Timing closure at 300 MHz: what moved the clock and what did not

The decode kernel asks `v++` for a 300 MHz kernel clock on the U280. When a link misses,
`v++` scales the clock down to what the routed design meets and still writes a bitstream
(unless a platform clock fails, see [floorplanning](floorplanning.md)). This page follows
the kernel's links from 189 MHz to about 295 MHz and says which changes moved the clock,
which did not, and how we read a failed link.

All links: one U280, shell `xilinx_u280_gen3x16_xdma_1_202211_1`, Vitis and Vivado
2023.2.2, TAPA 0.1.20250815, each link run once. *Link* numbers are from the routed design's
reports; *out of context* means a module synthesised or routed alone; *card* means measured
on the card.

## The sequence

| Bitstream | What changed | Routed WNS | Kernel clock |
|---|---|---|---|
| toy (a small configuration of the kernel) | whole-SLR floorplan | -1.951 ns | 189.2 MHz (scaled) |
| 1B, first | full 1B kernel; lane-shared element tasks; half-SLR floorplan above SLR0; a clock-enable replication step after placement | -0.475 ns | 262.6 MHz (scaled) |
| 1B, second | same netlist; spread placement (`SSI_SpreadLogic_high`), `AggressiveExplore` routing, an SLR-crossing optimisation step | -0.320 ns | 273.7 MHz (scaled) |
| 1B, third | second's routed design plus one post-route `phys_opt_design` pass | -0.290 ns | about 276 MHz (scaled) |
| 1B, with cycle counters | counters added; second's directives and post-route optimisation | -0.296 ns | 275 MHz (scaled); 274.8-275.1 MHz on the card |
| 1B, final | source fixes at the worst failing groups, a rewritten attention selection, re-solved floorplan | -0.093 ns | 299.8 MHz (scaled); **294.9 MHz on the card** |

Every bitstream in the table produced the emulator's outputs on the card. The tool's
reported clock and the clock measured on the card (cycle counters against wall time)
differed by 1.6 % on the final bitstream; we quote the measured one.

## Reading a failed link

The first post-mortem (the toy link) set the method used on every later link: open the
routed checkpoint read-only and class every failing endpoint by where it starts and ends,
whether it crosses an SLR, its pin type, its logic depth and its share of route delay.

What the toy link showed:

- **The miss was made in routing, not placement.** The placer's estimate after physical
  optimisation was -0.301 ns. Under congestion the router put routability ahead of timing
  and ended at -1.951 ns: about 1.65 of the 1.95 ns is route detour.
- **The failure was one hot spot, not the crossings.** Only 97 of 53,256 failing
  endpoints started and ended in different SLRs. 81 % ended in one half of SLR1, in the
  first clock-region rows above the SLR0|1 boundary.
- **Clock-enable nets turned congestion into failure.** 59 % of the failing endpoints were
  clock-enable pins. A stall-style HLS pipeline drives the enable of all its registers from
  one net; the worst path was one task's enable, 13,024 loads, 3.99 ns of route on that one
  net. The same kind of net (8,647 loads) met timing in an uncongested SLR.
- **No task failed on logic depth.** Every task met 300 MHz out of context, and the tasks
  that failed by most were not the ones with the least out-of-context slack.

## What moved the clock

- **Smaller enable nets.** Sharing lanes in the element-wise tasks cut the worst enables
  from 13,024 to 1,601 loads and from 6,777 to 1,327 (out of context). For the enables
  that remained above 4k loads, `phys_opt_design -force_replication_on_nets` after
  placement split a 5,402-load combinational enable into 19 drivers (the largest 460 loads)
  with no source change. Two other mechanisms (`FORCE_MAX_FANOUT` with `opt_design`, and
  with `phys_opt_design -fanout_opt` on a net that met timing) did nothing. Before this
  test, a LUT-driven enable had been thought impossible to replicate.
- **Spreading the placement.** Re-running placement and routing on the same netlist with a
  spreading directive, an aggressive routing directive and an SLR-crossing optimisation
  gained 11 MHz (262.6 to 273.7). It needed no new functional check, because the netlist
  did not change.
- **Fixing the worst groups at the source, and checking the fix routed alone.** On the
  second 1B link the 1,744 failing endpoints fell into 89 groups; 76-87 % of every failing
  path was route. If each group were fixed in turn, each would add about 1 MHz: no single
  fix closes 300 MHz, and the cause is design-wide density. The final link took the top
  groups' fixes (a register after a block RAM read, a request path in the memory
  multiplexer, a memory task's accumulate path), each checked by routing the module out
  of context: for example 0.26 to 1.02 ns and -1.13 to +0.97 ns of routed slack. Together
  with the attention selection rewrite and a re-solved floorplan, the final link met 299.8
  MHz by the tool's report. The contributions were not separated: the link with the source
  fixes alone was not completed.
- **Post-synthesis slack is no margin.** Tasks with +0.55 ns after synthesis failed in
  context, where the same paths spent 2.2 to 2.7 ns of a 3.3-3.7 ns data path in wires. The
  useful check for a fix is an out-of-context run through `route_design`.

## What did not move it

- **Floorplan rules for crossings**, once the recipe was applied: paths crossing an SLR
  were 0.2 to 5 % of the failing endpoints in the links we classified.
- **Memory adapters into block RAM.** The estimate was 22k LUT freed in SLR0. Measured out
  of context, one adapter at buffer depth 128 instead of 26 saved 162 LUT, added 1,562
  flip-flops and 13 block RAM tiles: for 32 adapters about -5.2k LUT and +50k flip-flops.
  The premise was wrong and the change was not made.
- **More post-route optimisation.** A second post-route `phys_opt_design` pass on the third
  bitstream gained nothing, and the same step on the counter link gained nothing.
- **Fusing element-wise tasks.** It would have saved little: one wide FIFO costs about 340
  LUT and one HLS task's control 10 to 100 LUT.
- **The per-SLR reset stage** of the toy link: 99 failing endpoints and -15 ns of TNS, not
  worth a change before the next link.

## Watching a link: what is a stop signal

A link of the 1B kernel took about six hours from placement. Watching the router's numbers
is tempting; most of them do not predict the end.

- **`Route 35-447`** ("Congestion is preventing the router from routing all nets ... will
  prioritize ... routing all nets over timing") was present in the failed toy link and
  absent from a link of the memory side that met 300 MHz. It is the one message we treat as
  a hard stop.
- **Slack after the router's first global pass is not a stop signal.** On the first 1B link
  it was -1.703 ns and -3,104 ns TNS; the link ended at -0.475 ns and gave a working
  bitstream. A rule that stopped on this slack, drawn from two earlier links, would have
  killed it.
- **Numbers during an incremental re-placement are not a stop signal.** On the final link
  the router tried an incremental placement change after its first route (-0.154 ns),
  showed -2 to -3.7 ns while re-routing, and reverted to the first result by itself.
- **The congestion messages of placement** (`Place 46-14`, `Route 35-448`, `35-581`,
  `35-3311`) appeared in links that failed and in links that met 300 MHz alike.

## Limits

- One kernel on one card, one toolchain version. Each link ran once; Vivado's run-to-run
  variation was not measured, and a few MHz between two links may be within it.
- The clock figures marked "scaled" are what `v++` chose from the routed slack; only the
  counter and final bitstreams were measured on the card.
- The 4k-load threshold for enable nets was read from two points (failed at 4.1k and above
  in a congested SLR, met at 8.6k in an uncongested one); treat it as a guide.
- Out-of-context runs time ports loosely; their slack does not carry over to the link.
