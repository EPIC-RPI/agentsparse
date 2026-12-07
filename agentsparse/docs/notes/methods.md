# Methods that paid off in agent-driven hardware work

This page collects the working methods that changed outcomes while coding agents built a
multi-SLR LLM decode kernel for the Alveo U280 with this framework. Each entry says what
was done, what it found, and what it rests on. It records approaches, not results, and it
claims for none of them that it is new or the best way. Most entries rest on one design;
where an entry rests on one or two cases, it says so.

Tier words used below: *simulation*, *out of context* (one module synthesised or routed
alone in Vivado), *link* (a routed `v++` link of the whole design) and *card* (a run on the
U280).

## 1. Simulate the composed kernel in RTL before any link

- **What.** RTL co-simulation of the whole task graph on a short call, with a diagnostic
  bench that reports, for every task, which stream it is waiting on.
- **What it found.** The first hang was a command loop that the HLS tool had pipelined by
  itself in stall style. TAPA's software simulation has no pipelines, so every software run
  had passed. Two RTL co-simulations of 47 and 62 minutes were this one hang, first read as
  slow runs. A link started on software-simulation evidence alone would have produced a
  bitstream that hangs at the first decode step, after a link of five to seven hours.
- **In all,** six hangs were found before any of them reached a link: three or four by
  co-simulation, two by a read-only audit of the HLS sources, one by analysis. They fall
  into a few classes, described in [HLS hangs](hls-hangs.md).
- **Then.** The two classes that depend on the RTL schedule became cheap detectors
  (`asp lint --hls-build`, `asp harness stall --gate auto`) and a source rule
  (`pipeline off` on command loops), so the next unit is checked for them in seconds rather
  than in a co-simulation. The other classes still need co-simulation or analysis at full
  size.
- **Limit.** A full decode step of the 1B model in RTL is too slow to co-simulate; at that
  size only short calls, such as a refused call, run in RTL.

## 2. Make the reference executable, and plant defects to prove each check can fail

- **What.** A NumPy emulator defines every bit the kernel computes, the error paths
  included. Every bench carries a planted defect that it must catch.
- **What it found.** On the card, all 12 fault cases returned the status words the model
  predicts, five of them cases never run in RTL. The other side: the stock RTL bench of the
  fixed-point Hadamard unit passed with the transform wrapped at 31 bits, because no case
  reached the top bits. A full-width case and a planted defect on the transform side were
  added after an independent review found the gap.
- **Rule that came out of it.** A planted defect per arithmetic path, not one per unit.

## 3. Measure accuracy on the hardware's exact arithmetic before building

- **What.** For the fixed-point replacement of the floating-point Hadamard rotation, a
  one-hour check on a GPU with a mirror of the integer model (bit-checked against the
  hardware's golden values), before and while the HLS was written; the full sweep ran in
  parallel with the hardware work.
- **What it found** (GPU emulation, WikiText-2, 16,376 tokens; float model perplexity
  13.19): a 24-bit input with full bit growth was at the noise floor (13.20); keeping 24
  bits with a shift per stage failed (14.20); 16 bits was not enough. The unit came out at
  about 37k LUT against about 99k for the floating-point transform and quantiser it
  replaced, in the same synthesis flow.
- **Why it worked.** The noise floor was measured first (an effectively exact variant moved
  the result by the same amount), so a change of +0.01 in perplexity was not mistaken for a
  loss.

## 4. Ask where the LUTs and wires go before trimming anything

- **What.** A read-only hierarchy breakdown of a routed link, and a count of what crosses
  each SLR boundary, by the task that drives it.
- **What it found** (link of the memory side, routed). The non-task logic was 66k LUT: 62 %
  memory adapters, 20 % relay stations, 14 % FIFOs. 76 % of it was shift registers, and
  about half of those existed only because TAPA adds a few grace entries to a declared
  depth of 32, which then needs two 32-deep shift registers per bit instead of one. Fusing
  element tasks, the obvious idea, would have saved little. Of 12,024 declared wires on the
  bottom SLR boundary of the 1B plan, about 2,900 were low-rate paths crossing as parallel
  full-width streams.
- **Side effect.** The breakdown exposed a counting error (LUT cells against LUT sites)
  that had inflated a rule of thumb, "placed logic is 1.3-1.5 times the tasks", and with
  it the reading that the 1B kernel did not fit.

## 5. Post-mortem a failed link by classifying every failing endpoint

- **What.** Open the routed checkpoint read-only, class every failing endpoint by place,
  path kind and pin type, then measure the suspected cause on the next design before
  changing it.
- **What it found** on a smaller configuration of the kernel (link, whole-SLR floorplan,
  scaled to 189 MHz): the miss was made in routing (-0.30 ns after placement, -1.95 ns
  routed); 59 % of the failing endpoints were clock-enable pins of stall-style HLS
  pipelines (one 13k-load enable net was 3.99 ns of the worst path); no task failed on
  logic depth. Details: [timing closure](timing-closure.md).
- **Correction: a stop rule that fired wrongly.** From this post-mortem a stop rule was
  drawn: stop the link when the router reports `Route 35-447` (routability before timing),
  or when slack after the router's first global pass is below -1.0 ns WNS or -1,000 ns
  TNS. It rested on two links. On the first 1B link the slack thresholds fired (-1.70 ns,
  -3,104 ns after the first pass, no `Route 35-447`). The link was let run, routed at
  -0.475 ns and gave the first 1B bitstream that matched the emulator on the card. On a
  later link the router tried an incremental re-placement, showed intermediate slack of
  -2 to -3.7 ns, and reverted it by itself. What holds: **only `Route 35-447` is a hard stop
  signal**; slack after the first pass and the numbers of a re-placement attempt are
  warnings, not reasons to stop.

## 6. Test a model out of sample before letting it steer a long run

- **What.** The floorplan occupancy model, fitted on one link, was made to predict another
  link before it was used.
- **What it found.** Errors of -1.6, -2.0 and +9.8 points per region. The tool's table is a
  ranking with a band of about 10 points, not a pass or fail.
- **Related.** A threshold carried across a change of units (crossing capacity counted on
  nominal wires, while only some Laguna columns are usable) drove absurd floorplans until it
  was re-based on the link that met timing. When a model's output looks wrong (a smaller
  design packing worse), suspect the tool first: the first "does not fit" table came from
  four tool defects, not from the design.

## 7. Prefer the configuration that has evidence

When half-SLR floorplans kept failing on the bottom SLR, the plan went back to the shape of
the one link that had met 300 MHz (the memory side alone in SLR0, left to Vivado as one
region), and the floorplanner was extended to express that shape. That link's routed
placement also showed that Vivado keeps each memory task on its port's side unprompted, so
the fix for a crowded right half was a change of port binding (images byte-identical), not
more floorplan rules.

## 8. Independent review before anything becomes a definition or steers a link

- **What.** A separate agent, given the code and not the builder's conclusion, reviews each
  framework branch and each hardware unit before it is adopted.
- **What it found** (examples): a balancing step that still kept over-full regions, caps
  and reports in different units, a calibration never tested out of sample, and the bench
  gap of item 2.
- **Cost.** About one agent-hour per review; each finding would otherwise have cost a link
  or a wrong claim. Across the project, independent review caught a quarter of all logged
  agent mistakes ([failure taxonomy](agent-failures.md)).

## 9. How long jobs were run

- Long jobs (links, sweeps, co-simulations) start detached and write a completion marker
  with their exit code; one watcher waits on each marker. Agents do not poll. This came out
  of an overnight budget overrun caused by polling loops.
- A stopped script is read before it is believed: three "failures" on one morning were a
  wall-clock watchdog, a usage error and a missing ROM data file.
- When several changes wait on the same long chain (checks, then a link), fold them onto
  one branch and run the chain once; keep the earlier branch as the record of each change.
- Link stages are separated (prepare, optimise with a dry run, place and route), so the
  cheap failures surface before the expensive stage.

## Limits

- One design (a decode kernel for a 1B model), one board (U280, shell
  `xilinx_u280_gen3x16_xdma_1_202211_1`), one toolchain (Vitis and Vivado 2023.2.2,
  TAPA 0.1.20250815), one project. Nothing here has been tried on a design
  outside that kernel.
- The stop rule was drawn from two links and the occupancy model fitted on one; every link
  was run once, and run-to-run variation of Vivado was not measured.
- Items 5 to 7 are about timing and floorplanning; their numbers belong to this kernel and
  this shell.
