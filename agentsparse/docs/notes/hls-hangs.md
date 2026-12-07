# Hangs in HLS dataflow designs, and how to catch them before a link

A dataflow kernel that hangs on the card costs a link of several hours to find out, and a
hang on the card says little about where it is. While agents built a decode kernel as a
TAPA task graph of HLS and RTL tasks, every hang we met was found before a link. This page
lists the classes, the evidence each needs to show itself, and the order of checks that
caught them. The two classes that need the RTL schedule, and the framework's detectors for
them, are documented in detail in [`docs/verification.md`](../verification.md) ("Two HLS
hangs only co-simulation shows"); this page places them among the others.

Tiers: *software simulation* (TAPA's C++ simulation of the graph, no pipelines), *C
simulation* (Vitis HLS of one task), *stall harness* (one task's generated RTL under
back-pressure, `asp harness stall`), *RTL co-simulation* (the whole graph in RTL),
*card*.

## The hangs we found

Six hangs were found in the decode kernel before any link: three or four by RTL
co-simulation, two by a read-only audit of the HLS sources, one by analysis. None reached
a card. Their classes:

| Class | What happens | Shows in | Did not show in |
|---|---|---|---|
| 1. Stalled pipeline over commands | a loop that the HLS tool pipelined in stall style holds its last output until the next input arrives; when the next input waits for that output (a done token), the graph deadlocks | RTL co-simulation; the schedule in the generated RTL | software simulation (no pipelines), C simulation, the stall harness with free inputs |
| 2. Read scheduled before its request | "write the request, then read the answer" in straight-line or unrolled code; the scheduler puts the blocking read in an earlier FSM state than the write, or in the same one | RTL co-simulation; the schedule report | everything that offers the answer before the request is sent |
| 3. A cycle through bounded FIFOs that only closes at full size | a drain that passes through several tasks fills FIFOs of fixed depth; at the toy size (6 frames per engine) it fits, at the 1B size (64 frames) it closes a cycle | analysis of the graph at the real dimensions, then RTL at that size | the executable model (its FIFOs are unbounded), every toy-size run |
| 4. Header before frame | a write client sends a frame's header before it holds the whole frame; through a shared write server, a planted early header hung the model | the model, once it was given a mode that runs units late | runs where every unit is prompt |

The audit of every HLS source in the kernel for classes 1 and 2 found the known cases,
one confirmed request/answer hang in the current build, and two new class-2 deadlocks on
an error path that only the 1B configuration has. It found no new class-1 case: every
pipelined loop either ended on a last flag or a count, or used only guarded or
non-blocking stream operations. A loop that ends on its last word drains when it exits, so
frame loops are safe; command loops that span several commands are the hazard.

## What each class needs to show

- **Class 1 and 2 need the RTL schedule.** Software simulation runs tasks as coroutines with
  no pipelines and cannot show either. The first class-1 hang made two RTL co-simulations of
  47 and 62 minutes look like slow runs. A diagnostic bench that prints, per task, which
  stream it is waiting on, localised the next hang in two to four minutes.
- **Both also need the right stimulus.** A bench that offers every input at once hides
  them: the next command releases a held word, and an answer offered early satisfies a read
  scheduled too soon. The stall harness therefore gates inputs on outputs
  (`--gate IN:OUT[:K]`, `--gate auto`): input frame n + K is offered only after output frame
  n was taken. On the kernel's real request/answer task the harness passed the faulty RTL
  ungated and deadlocked it under `--gate auto`, naming the held stream; the fixed RTL
  passed.
- **Class 3 needs real depths and real counts.** Our executable model used unbounded FIFOs,
  so it could not show the drain cycle; neither could the toy configuration. The same holds
  for response sizing: each multiplexed response stream must hold its client's largest
  response, a requirement the unbounded model cannot check and which was written into the
  kernel's contract as a rule for the graph.
- **Class 4 needs units that run late.** Adding a run mode in which units are slow made
  the planted early header hang the model.

## The checks, cheapest first

1. **`asp lint --hls-build DIR`** (seconds): reads the schedule reports of a TAPA or Vitis
   HLS build and flags class 1 (a pipelined outer loop that stalls on an empty input and
   writes at a later iteration) and class 2 (a FIFO read in an earlier state than a write
   before it in the source, or in the same state). On the kernel's builds it found 4 of 4
   known hangs on the builds before their fixes and nothing on the fixed builds, plus one
   real hazard in a test scaffold and one benign finding; it read the full kernel's build
   in 1.7 seconds. Run it after every
   compile: the next compile may schedule differently.
2. **`asp harness stall` with gates** (seconds per task): one task's generated RTL with
   seeded gaps on its inputs and back-pressure on its outputs, compared word for word with
   C simulation, and a watchdog that names the stream each side waits on. In a small
   two-task HLS study run by a fresh agent, it named a real deadlock in 5 seconds that C
   simulation, every record and the vendor's co-simulation (which hung without a report)
   had missed.
3. **A negative control at reduced depth.** A twin of the graph with shallow FIFOs must
   deadlock; if it stops deadlocking after a change, the change removed the cycle the
   control relied on, and the control has to be replaced, not dropped.
4. **RTL co-simulation of the composed graph on a short call**, with a diagnostic bench.
   This is what found the first hang, and it is the check that sees a cycle through
   several tasks, which the per-task harness cannot. At the full 1B size only short calls
   are practical.

## Rules that came out of it

- `#pragma HLS pipeline off` (or the flushable style) on every loop that reads a command or
  request stream and writes another task's stream, unless it exits after each command; then
  check the HLS log's "pipeline type" line for that loop. Under TAPA, free-running pipelines
  are turned off and a study's own pipeline-style setting is not read.
- Every blocking read of an answer sits behind a real dependence on its request: a separate
  loop or region entered after the write, or a non-blocking poll. Check the next schedule
  report.
- Size every FIFO on a drain or response path from the real dimensions, not from the toy.

## Slow is not hung, and hung is not slow

Watchdogs mislead in both directions. Several runs in this project were called failures that
were wall-clock limits on slow, niced runs (a 300-second limit on a call of about 300
seconds; a 600-second limit on a 43-minute call reported as a deadlock). The first two
co-simulations went the other way: a deadlock waited on as a slow run. A watchdog should
fire on lack of progress (no handshake for N cycles while words are owed), not on wall
time, and its report should say which stream each side was waiting on.

A related tool limit: TAPA's own co-simulation bench queues register writes in 64-deep
FIFOs and could not start the 1B kernel, which has 96; the diagnostic bench was needed.

## Limits

- One kernel family (a toy and a 1B decode kernel), built with TAPA 0.1.20250815 and Vitis
  HLS 2023.2.2. The class list is what this kernel showed, not a complete taxonomy.
- The lint scan reads `ap_fifo` reads and writes inside one module's schedule. It does not
  see m_axi requests and responses, a read inside a sub-call, or a request answered through
  another task ([`docs/verification.md`](../verification.md), "What neither sees").
- The stall harness runs one task at a time; a cycle through several tasks needs RTL
  co-simulation of the graph.
- Classes 3 and 4 have no automatic detector in the framework.
