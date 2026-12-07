# Back-pressure check of a generated dataflow task: design note

*Written before the code; section 6 records what changed while it was built.* A first-class way to run an HLS dataflow task's generated RTL (a Vitis HLS or
TAPA task with stream interfaces) under seeded back-pressure, compare its output streams
with C simulation's, and name what is blocked when it hangs, before anyone spends a link
on it.

## 1. Why

C simulation of a dataflow region calls its processes one after another, with unbounded
streams: a producer runs to the end before its consumer starts. It cannot see a deadlock
that needs two processes to run at once against a bounded FIFO, the commonest one being a
feeder that fills an internal FIFO (depth 2 by default) while it still owes another stream
that its consumer needs first. Such a task passes C simulation and synthesis and hangs in
RTL, or on the card, with no message. Finding it by hand means a stall detector, a VCD and
time. The same bench also catches mis-ordering and dropped or extra words under input gaps
and output back-pressure, which a bench at full rate does not exercise.

## 2. Where it fits

The harnesses under `asp harness` are stand-ins for a study unit's landing spot, with a
baseline in the same wrapper; their units are RTL written to the framework's port
contracts. This check is different in kind: its device under test is RTL a tool generated
(Vitis HLS `syn/verilog`, a TAPA work directory's `hdl/`), its ports follow that tool's
naming, and it may live outside any study. It does not measure a landing spot and has no
baseline. It is a pre-link functional check, the RTL counterpart of C simulation.

Command surface: a subcommand of the existing `asp harness` group, **`asp harness
stall`**, rather than a new top-level command (it is a harness in the plain sense: a bench
around a task). It never needs a study; inside one it changes nothing in it.

```
asp harness stall RTL [RTL ...] --top TOP [--spec streams.json]
                  --stream NAME=FILE ... [--scalar NAME=VALUE ...]
                  [--stall 0.3] [--seed 1 ...] [--watchdog 2000] [--max-cycles N]
                  --out DIR [--json]
asp harness stall RTL ... --top TOP --describe        # print the derived description
```

`RTL` is files or directories of `.v`/`.sv`. The **interface description** (which ports
form which stream, their direction, data width, the clock, the reset and its polarity, the
block-level control) is derived from the top's port list by the naming the two tools use
(Vitis HLS `ap_fifo`: `X_dout/X_empty_n/X_read`, `X_din/X_full_n/X_write`; `axis`:
`X_TDATA/X_TVALID/X_TREADY`; TAPA: `X_s_dout/X_s_empty_n/X_s_read` with the `X_peek_*`
copies, `X_s_din/X_s_full_n/X_s_write`; `ap_ctrl_hs`, `ap_ctrl_none`), and can be written
out (`--describe`), edited and given back (`--spec`) where the naming is not recognised.
Stream files are what C simulation fed and produced, one hexadecimal word a line (the
full port word: a TAPA stream's end-of-transaction bit is its top bit).

Modules, one job each, in `agentsparse/harness/stall/`:

| Module | Job |
|---|---|
| `ports.py` | one Verilator `--json-only` run of the sources: the top's ports (name, direction, width) and the instance tree with each instance's module and parameters |
| `spec.py` | the interface description: derive it from the ports, read and check a given one |
| `fifos.py` | internal FIFOs found in the instance tree by their ports (`if_full_n`, `if_empty_n`, the convention of both tools' FIFO modules), with depth and width |
| `bench.py` | generate the SystemVerilog bench and its C++ main from a description |
| `run.py` | compile once with Verilator (through `hwtools.launch`), run each (stall, seed), collect |
| `report.py` | parse the bench's report lines into the run record; the text report |
| `cli.py` | the subcommand |

Wrapping rather than writing: the simulator is Verilator (already the framework's), the
port list and hierarchy come from Verilator's own elaborated tree, not from a parser of
ours. What is ours is the bench generator and the report, which no installed tool provides
for an isolated task (section 5).

## 3. The bench

- Inputs: each input stream is fed from its file. A gap (stall) is inserted before a beat
  with the given probability; once a beat is offered it is held until accepted (a FIFO's
  `empty_n` and an AXI-Stream `TVALID` may not fall without a transfer).
- Outputs: each output's ready (`full_n`, `TREADY`) is low each cycle with the given
  probability.
- Stalls are seeded per interface (a 32-bit xorshift in the bench, seeded from the run's
  seed and the interface's index), so a run is reproduced by its seed on any host.
- Scalars are driven constant; `ap_start` is held until `ap_ready` (one call).
- Output words are compared with the expected file as they arrive: first mismatch per
  stream (index, got, want), extra beats, beats missing at the end.
- Watchdog: no handshake on any stream (and no `ap_done`) for `--watchdog` cycles while
  input remains, an output word is owed or `ap_done` is owed is a FAIL. The report names,
  per stream, beats done of total, the last handshake cycle, and what it waits on:
  `ready` (an input offered but the task does not read it), `valid` (an output owed but
  the task does not write it), or nothing (finished); then every internal FIFO found with
  its `full_n`/`empty_n` at that cycle, its depth and its instance path.
- `--max-cycles` bounds a run that never goes quiet (a livelock).
- Each invocation runs stall rate 0 and the given rate (each given seed), from one
  compiled model, and reports the cycles from the start to `ap_done` (or to the last
  output word under `ap_ctrl_none`) of each.

## 4. The record of a run

`DIR/stall.json` (and the text report `DIR/stall.txt`), never `results/records.jsonl`
(the command; the `stall` step of an hls study records, section 6):

- inputs: the top, the source files with their sha256, the description used and whether
  it was derived, the stream files with their sha256 and word counts, the scalars;
- tools: Verilator's version, the bench generator's own version;
- the internal FIFOs found (path, module, depth, width);
- per run: stall rate, seed, watchdog, verdict (`pass`, `deadlock`, `mismatch`,
  `timeout`, `unconsumed`), cycles, per stream (beats, total, last handshake, waits on,
  first mismatch), FIFO states at the end or at the watchdog;
- the overall verdict: PASS only when every run passed. Exit code 0 PASS, 1 FAIL, 2 could
  not start, 3 the simulator is absent (the shared table, `agentsparse/exits.py`).

## 5. Survey: open tools that simulate HLS dataflow and report deadlocks or FIFO sizing

Read from the tools' own pages and papers (late 2026); nothing was installed or cloned.

| Tool | Licence | Needs | Deadlock / FIFO sizing | On our Vitis HLS 2023.2 output |
|---|---|---|---|---|
| Vitis HLS C/RTL co-simulation (`cosim_design`) | AMD proprietary, already installed | Vitis HLS + xsim; the HLS project and its C test bench | Deadlock detection on by default (UG1399 2023.2): stops with `DEADLOCK DETECTED`, lists the processes and channels (FULL/EMPTY) of each cycle; `config_cosim -enable_fifo_sizing` profiles and proposes depths | Yes, for a Vitis HLS project: on the regression example it found the deadlock and named both processes and FIFOs (section 6). Needs the HLS project and its C test bench, so not tried on a TAPA task; an `hls` slot (about a minute with C simulation and synthesis on the example) |
| TAPA fast co-simulation (`tapa cosim`, host `--bitstream=x.xo`) | MIT (TAPA) | TAPA (installed, 0.1.20250815), `tapa pack` to an `.xo`, xsim; current TAPA also a Verilator backend (5.044+) | No detector: an opt-in wall-clock timeout and, in current releases, periodic `progress[port]` lines with full/empty counts per stream, read by hand | Runs on a whole TAPA kernel with its AXI memories, not on one task; our installed version predates the documented Verilator backend (not checked) |
| TAPA software simulation | MIT | TAPA | Current releases warn after `TAPA_STALL_WARN_SECONDS` without stream progress and name a blocked channel | C++ level; whether FIFO depths are bounded as in RTL is not documented; not RTL |
| LightningSim / LightningSimV2 | AGPL-3.0 | conda environment, Vitis HLS on the host, the HLS solution directory and an instrumented C test bench (LLVM trace) | Detects deadlocks from its event graph at no cost; re-evaluates many FIFO depths without re-simulating | Tested by its authors on Vitis HLS 2021.1 only ("expect any recent version to work"); 2023.2 unverified; Vitis HLS designs only, no TAPA; V2 does not support nondeterministic (non-blocking) behaviour |
| FIFOAdvisor | AGPL-3.0 | conda environment including LightningSim; a synthesized Vitis HLS solution and a representative test bench | FIFO depth search (latency vs BRAM) that avoids deadlocks, seconds per design | Same version question as LightningSim; no released versions |
| OmniSim | paper (2025); no source repository found, only a benchmark repository | LLVM passes over the HLS front end's bitcode, a runtime library | Reports `DEADLOCK DETECTED` when every thread is blocked; handles non-blocking FIFO access and cyclic dataflow | Evaluated on Vitis HLS 2021.1; not installable as far as could be found |
| Verilator | LGPL-3.0 / Artistic-2.0, installed (5.050) | nothing new | none of its own | Yes: what this harness wraps |

Sources: the AMD UG1399 2023.2 pages "Cosim Deadlock Detection" and `config_cosim`; the
TAPA documentation (fast co-simulation, runtime flags, co-simulation issues) and its
repository's licence; the LightningSim, LightningSimV2 (arXiv 2404.09471), FIFOAdvisor
(arXiv 2510.20981) and OmniSim (arXiv 2508.19299) papers and repositories.

**Recommendation.** Install nothing now. (1) For a Vitis HLS design,
run Vitis HLS's own co-simulation before a link: it is installed and licensed, and on the
regression example it found this deadlock class as fast as this harness, with a better
report (the processes in the dependence cycle, not only the FIFOs); a small later package
could run it from `asp` in an `hls` slot. (2) Use this harness where co-simulation does
not reach or does not look: a TAPA task, RTL with these port names that has no HLS project,
and seeded random back-pressure on every port with outputs compared word by word (whether
co-simulation's bench applies back-pressure to a top-level `ap_fifo` output was not
checked); it needs no vendor slot. (3) Ask for LightningSim/FIFOAdvisor only if FIFO
*sizing* (rather than detection) becomes a recurring need: both are AGPL-3.0 (fine to run
as separate tools on the workstation, not to vendor into this Apache-2.0 repository), need
their own conda environment and are unverified on 2023.2; a trial would go into a separate
environment, after approval.

## 6. Out of scope, and changes while building

Out of scope: memory-mapped (`m_axi`) interfaces and `s_axilite` control (a whole kernel
with its memories belongs to TAPA's co-simulation or to the floorplan check's cocotb bench
with cocotbext-axi); more than one call (`ap_ctrl_chain` overlap); FIFO depth search; a
record in a study's `results/records.jsonl` (that needs a decision on its link and tier
under `docs/contracts/results.md`; decided and built since, below); proving deadlock freedom (a seeded run finds a
deadlock, it does not prove its absence); timing or cycle claims for the card.

Changes while building:

- A sixth module, `words.py` (reading, checking and normalising stream files), and the
  verdict `missing` (quiet after `ap_done` with output words owed: the task ended short)
  kept apart from `deadlock`.
- The record carries per stream the cycles the bench stalled it, so a reviewer can see
  the stall rate was applied.
- Report cycle numbers are `asp trace`'s on the run's VCD (`--vcd`), and a failing run's
  report prints the `asp trace` command.
- A one-line hint when a data FIFO is full beside an empty one at a deadlock. It is a
  heuristic on the FIFO states only (it does not know which processes share which
  FIFOs) and names every empty FIFO, including Vitis HLS's scalar copies (`groups_c_U`).

Measured on the regression example (`tests/data/stall/pair`, Vitis HLS 2023.2, 32 words):
C simulation passes both variants. This check: fa 2 deep FAILs at stall 0 and 0.3 (two
seeds), `a` 2 of 32 words taken and waiting on ready, `b` 0 of 32 waiting on ready,
`out_r` 0 of 32 waiting on valid, `fa_U` FULL (2 of 2), `fb_U` EMPTY; fa 8 deep PASSes in
87 cycles at stall 0 and 120 and 124 at 0.3; about 5 s a check (compile and three runs).
Vitis HLS's co-simulation (`cosim_design`, run once through `build.py --cosim`, 15 s for
the step) reports the same deadlock (`DEADLOCK DETECTED at 3480000 ns`, dependence cycle:
`combine_U0` blocked by empty `fb_U` written by `feed_U0`, `feed_U0` blocked by full
`fa_U`) and passes the 8-deep variant. TAPA's own RTL of a leaf task (`FpNb` of the
floorplan check's kernel) passes under stalls with the TAPA dialect.

Changes in bench version 2; section 3 is superseded where they differ:

- Output back-pressure on `ap_fifo` and TAPA outputs is a modelled two-word FIFO whose
  reader stalls with the given probability, so `full_n` falls only after a write and rises
  only when a word is read, as a real FIFO's. The first version dropped `full_n` at random,
  which failed a task that is right against any FIFO (it writes from `full_n` sampled a
  cycle earlier). AXI-Stream keeps a random `TREADY`, which the protocol allows.
- An input's data ports carry a poison word while no word is offered.
- Without block control a run ends only after `--watchdog` quiet cycles past the last
  expected word (it ended 64 cycles after it, so a later extra word passed), and an output
  with no expected words is refused there.
- Occupancy inputs (`X_num_data_valid`, `X_fifo_cap`) and scalar results (`X_ap_vld`) are
  refused without a description instead of being driven with invented values or left
  unchecked in silence; every task output must be placed, and the report lists the
  outputs not checked and the inputs held constant.
- The printed `asp trace` command names the bench's scope (`--scope asp_stall_tb`);
  `asp trace` says "no signal matched" on an empty table instead of failing.
- The hint leaves out Vitis HLS's scalar copies (`<scalar>_c_U`); a deadlock report
  suggests `--watchdog`; stall counts are gap cycles inserted (inputs) and ready-low cycles
  while a word is owed (outputs), 0 at stall 0.
- Pinned by tests: a pass needs `ap_done` under block control, input gaps are inserted,
  an offered input is never withdrawn, streams draw independent sequences, `ap_ctrl_chain`
  runs, a run leaves nothing in the current directory.

Changes in bench version 5 (the stall check as a study step, and a shared producer):

- **A study step.** `study.toml [stall]` gives an hls study a `stall` step in `asp regress`
  (module `step.py`: read `[stall]`, find the vector cases, run the check once per case,
  one result a point), after `hls` and before `sim_rtl`: the generated RTL exists from
  `hls` on, and a brief that stops at `sim_rtl` (whose rung `asp next` prints as `--through
  sim_rtl`) runs it. It records link `function`, tier `sim_rtl`, harness `stall`
  (`docs/contracts/results.md`, "Stall checks"); a failed record fails the step. The
  vectors come from the C testbench (`hls_tb::stall_stream`, `hls_tb::stall_scalar` in the
  package's `hls_tb_stall.h`, a header of its own so that no earlier record goes stale: one hex file a stream and one file a scalar under
  `build/<point>/vectors/stall/<case>/`), so nothing is typed by hand and a fix is checked
  by the next regression. Decided: an rtl study does not get the step (its `[stall]` is
  refused, its RTL is checked with the command); each vector case is one check (one
  compile), since the scalars differ per case.
- **Shared producer** (`run.producers_for`, the bench's `producer` blocks): two or more
  inputs written by one producer in turn with blocking writes into a channel per stream,
  DEPTH words deep (default 2, Vitis HLS's default stream depth): the producer writes its
  next word when that stream's channel has room, the task reads each channel as a FIFO,
  and one stall draw serves the producer. The first version offered the next word only
  after the task had taken the last (a channel that holds nothing, now `@0`), stricter than
  any real region: a task that reads b before a deadlocked under it and runs behind a real
  producer. Decided: the order is given (round robin
  call by call by default, or a file of stream names, each call's stretch holding exactly
  that call's words), not derived from the C testbench's write order; a testbench may
  write a per-case order file and name it in `[stall] producers`. The report's `producer`
  line names the depth, the stream the producer is blocked writing and that channel's
  fill; its other streams wait on `producer`, not on a gap.
- **`ap_fifo` arguments ending in `_s`.** `X_s_dout/X_s_empty_n/X_s_read` was read as the
  TAPA stream `X` (dialect tapa) even on a Vitis HLS top; it is TAPA's only when some
  stream of the top has its peek copy, else the `ap_fifo` stream `X_s` (the fresh user
  had to type `--stream kv=...` for an argument `kv_s`).

Measured on a copy of the fresh user's study (top-4 selection and a gather as two tasks;
a one-producer variant with a splitter task; Vitis HLS 2023.2 csynth, Verilator; three
vector cases, stall 0 and 0.3 with two seeds): independent inputs PASS (9 runs); one
producer with the value FIFO 2 deep, every case DEADLOCK at stall 0, `val_s_U` FULL (2 of
2) beside `score_s_U` and `rec_s_U` EMPTY, the step and the regression failed; the value
FIFO a frame deep, PASS. `producers = [["score_s", "val_s"]]` on the independent-inputs
design, without its splitter, deadlocks with channels 2 words deep (round robin): the
producer blocked writing `val_s`, its channel full (2 of 2), the task reading scores
only; also with channels that hold none (`@0`); with an order file that writes a
frame's scores before its values it passes.
