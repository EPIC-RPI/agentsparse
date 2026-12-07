# Worked examples you can run without a vendor licence

Each runs in seconds from a clone, on files the repository ships. The outputs below are
pasted as printed on 2026-11-28 (the output directory shortened to `OUT`).

| Example | What it shows | Needs |
|---|---|---|
| [`stall/`](stall/) | the back-pressure and deadlock bench on generated-RTL-shaped tasks: one deadlocks, one passes under random stalls | Verilator |
| HLS schedule lint (below) | the two HLS hangs only co-simulation shows, found in a TAPA work directory's reports | nothing |
| [`floorplan/`](floorplan/) | `asp floorplan solve` on a hand-written task graph and the U280 model the package ships | AutoBridge's environment |

What each check sees and misses: the stall bench runs the generated RTL itself, so it sees
a deadlock that a seeded run reaches, never the absence of one; the schedule lint reads
HLS's reports and RTL, so it sees the two scheduling patterns it knows, in every state,
without running anything; vendor co-simulation runs the whole design and sees what the
test drives. None of them proves a design free of deadlock
([`../verification.md`](../verification.md), [`../harnesses.md`](../harnesses.md)).

## The stall bench: `stall/run.sh`

The tasks are `cn_pair` and `cn_pair_deep` in `tests/data/stall/canned/cn_pair.v`: a
feeder forwards a group of 4 words of `a` into the internal FIFO `fa`, then 4 words of `b`
into `fb`; a consumer pops both together and writes `3a + b`. In `cn_pair`, `fa` is two
deep, so the feeder blocks on it while it still owes `fb`, and the consumer waits on the
empty `fb`: a deadlock a sequential C model cannot show. In `cn_pair_deep`, `fa` holds a
whole group. The stream files are 16 random 16-bit words each and the expected words.

```
$ asp harness stall tests/data/stall/canned --top cn_pair ... --stall 0.3 --seed 1 --watchdog 300
asp harness stall: FAIL (cn_pair; 2 runs, watchdog 300 cycles)
  gates: none (every input offered from the start)
  outputs not checked: ap_idle
run stall 0.00 seed 1: DEADLOCK at cycle 314: no handshake for 300 cycles (started at cycle 10; ap_done not seen)
  stream  dir      beats  last hs  waits on
  a       in      2/16         13  ready: the task does not read it
  b       in      0/16          -  ready: the task does not read it
  out_r   out     0/16          -  valid: the task does not write it
  internal FIFOs (state when the run ended):
  u_core.fa_U  depth 2    FULL (2 of 2)  [cn_fifo]
  u_core.fb_U  depth 2    EMPTY (0 of 2)  [cn_fifo]
  hint: FULL u_core.fa_U beside EMPTY u_core.fb_U: a producer blocked on a full FIFO while its consumer waits on an empty one (C simulation, which runs processes one after another, cannot see this); deepen the full FIFO or interleave the producer's writes
  if the task computes for more than 300 cycles between transfers, this is no hang: run again with a larger --watchdog
run stall 0.30 seed 1: DEADLOCK at cycle 314: no handshake for 300 cycles (started at cycle 10; ap_done not seen)
  stream  dir      beats  last hs  waits on
  a       in      2/16         13  ready: the task does not read it
  b       in      0/16          -  ready: the task does not read it
  out_r   out     0/16          -  valid: the task does not write it
  internal FIFOs (state when the run ended):
  u_core.fa_U  depth 2    FULL (2 of 2)  [cn_fifo]
  u_core.fb_U  depth 2    EMPTY (0 of 2)  [cn_fifo]
  hint: FULL u_core.fa_U beside EMPTY u_core.fb_U: a producer blocked on a full FIFO while its consumer waits on an empty one (C simulation, which runs processes one after another, cannot see this); deepen the full FIFO or interleave the producer's writes
  if the task computes for more than 300 cycles between transfers, this is no hang: run again with a larger --watchdog
cycles from ap_start to ap_done (or to the last output word): stall 0.00 seed 1: DEADLOCK; stall 0.30 seed 1: DEADLOCK
record: OUT/pair/stall.json
(exit 1: 1 is a failed check)

$ asp harness stall tests/data/stall/canned --top cn_pair_deep ... --stall 0.3 --seed 1 --seed 2
asp harness stall: PASS (cn_pair_deep; 3 runs, watchdog 2000 cycles)
  gates: none (every input offered from the start)
  outputs not checked: ap_idle
run stall 0.00 seed 1: PASS, 36 cycles
run stall 0.30 seed 1: PASS, 43 cycles
run stall 0.30 seed 2: PASS, 51 cycles
cycles from ap_start to ap_done (or to the last output word): stall 0.00 seed 1: 36; stall 0.30 seed 1: 43; stall 0.30 seed 2: 51
record: OUT/deep/stall.json
(exit 0)
```

The FAIL names the blocked streams and the full/empty FIFO pair; the record
(`stall.json`) holds the same per run.

## The HLS schedule lint: `asp lint --hls-build`

On the TAPA work directory the tests use (`tests/data/hlsscan/work`: HLS's RTL and
schedule reports of three small tasks; the C++ sources they cite are not shipped, the
reports carry their line numbers):

```
$ asp lint --hls-build tests/data/hlsscan/work
HS1 Demux: dmx_loop
  loop dmx_loop of task Demux is its task's outer loop, pipelined: its first iteration stalls on empty in_s and it writes out_0_write in a later one, so it holds the word it read until the next input comes. If that input waits for the held output: deadlock (co-simulation only). Fix: #pragma HLS pipeline off on the loop (or style=flp) and check the log's 'pipeline type' line; TAPA turns free-running pipelines off
  in tests/data/hlsscan/work/hdl/Demux_Demux_Pipeline_dmx_loop.v
HS2a Ask: state 2: read rsp; state 4: write req
  the read of rsp (/work/cpp/ask.cpp:22) is scheduled in state 2, before the write of req (/work/cpp/ask.cpp:20) in state 4 that comes first in the source: if the read waits for an answer to that write, the task waits forever (co-simulation only). Fix: a real dependence (read in a separate loop or region after the write, a non-blocking poll entered after it, ap_wait())
  in tests/data/hlsscan/work/report/Ask.verbose.sched.rpt
HS2b Ask: state 4: write req, read ack
  state 4 writes req (/work/cpp/ask.cpp:20) and reads ack (/work/cpp/ask.cpp:21) together: the state waits for both, so a read of the answer to that write never completes (co-simulation only); waive it when the two channels are not a request and its answer
  in tests/data/hlsscan/work/report/Ask.verbose.sched.rpt
HS2a Tok: state 1: read late; state 2: write tok
  the read of late (/work/cpp/tok.cpp:43) is scheduled in state 1, before the write of tok (/work/cpp/tok.cpp:40, in send_tok) in state 2 that comes first in the source: if the read waits for an answer to that write, the task waits forever (co-simulation only). Fix: a real dependence (read in a separate loop or region after the write, a non-blocking poll entered after it, ap_wait())
  in tests/data/hlsscan/work/report/Tok.verbose.sched.rpt
asp lint --hls-build: read 3 RTL modules (2 pipelined loops), 2 schedule reports, 6 task(s) of a TAPA work directory; 4 finding(s), 4 not waived
rules and fixes: docs/verification.md, 'Two HLS hangs only co-simulation shows'
```

Exit 1: four findings not waived. Each names the task, the HLS state, the source line and
the fix; the rules are in [`../verification.md`](../verification.md), "Two HLS hangs only
co-simulation shows".

## The floorplan: `floorplan/run.sh`

[`floorplan/graph.json`](floorplan/graph.json) is a task graph written by hand (the form
of [`../floorplan.md`](../floorplan.md), "Without TAPA"): `load_0` (HBM[0]) feeds two
120k-LUT `comp` tasks in a 512-bit chain to `store_0` (HBM[1]), too large for one SLR.
[`floorplan/link.ini`](floorplan/link.ini) binds the two ports.

```
$ asp floorplan solve --platform agentsparse/flow/data/fit_u280_region.json --graph graph.json --connectivity link.ini --out OUT
asp floorplan solve: 4 tasks (areas: 0 routed, 0 HLS estimate, 4 from the graph file), strategy SLR_LEVEL_FLOORPLANNING, shell xilinx_u280_gen3x16_xdma_1_202211_1
  SLR0     2 tasks, LUT 110,000 kernel + 34,538 platform (31.9 % of what the platform leaves); LUT share 38 % (no occupancy calibration)
  SLR1     1 tasks, LUT 120,000 kernel + 405 platform (34.2 % of what the platform leaves); LUT share 34 % (no occupancy calibration)
  SLR2     1 tasks, LUT 120,000 kernel + 8,906 platform (32.8 % of what the platform leaves); LUT share 34 % (no occupancy calibration)
  worst slot: SLR0 at a predicted LUT share of 38 %
  FIFOs between SLRs: 3 of 3; FIFO wires per boundary: 0-1 1,024, 1-2 1,024
  widest crossing at one task, boundary 0-1: load_0 512, comp_0 512, comp_1 512
  widest crossing at one task, boundary 1-2: comp_0 1,024, load_0 512, comp_1 512
  WARNING SLR boundary 1-2: comp_0 1,024 FIFO wires cross at one task (provisional limit 600: one routed U280 link met 300 MHz with at most 462, one that missed it had 772 to 1,321); a task's bundle uses the Laguna next to it
(floorplan: OUT/floorplan.json; AutoBridge's files beside it)
```

`floorplan.json` puts the two HBM tasks in SLR0 by their ports and one `comp` in each of
SLR1 and SLR2:

```json
"slr": {"comp_0": 2, "comp_1": 1, "load_0": 0, "store_0": 0},
"boundary_wires": {"0-1": 1024, "1-2": 1024}
```

The warning is the chain's shape, not a solver fault: the chain leaves SLR0 and comes
back, so two 512-bit streams cross each boundary, and the task in SLR2 carries both of
its boundary's crossings. With TAPA, `asp floorplan apply` then rewrites the top for this
floorplan ([`../floorplan.md`](../floorplan.md)).
