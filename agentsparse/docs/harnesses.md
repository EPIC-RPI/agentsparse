# Choosing a harness

A **harness** is a ready-made stand-in for the subsystem your unit would sit in (its *landing
spot*): it supplies traffic, memory or streams, hardware counters, and a **baseline unit** in
the exact same wrapper, so every candidate measurement has an apples-to-apples baseline beside
it. Its counters record **transferable coefficients** — for example `requests`,
`beats_per_request`, and `preamble_cycles`, which separate your unit's access pattern from
the U280's specific 300 MHz / 17-burst port so `asp project` can test what would have to hold
under another memory's bandwidth, latency, and queue depth ([`docs/project.md`](project.md)).

The binding harness rules live in `docs/contracts/harness.md`; each harness has a how-to
`README.md` (and `CALIBRATION.md` where measured on silicon) under
`agentsparse/harness/<name>/`. A harness answers the **`behaviour`** link; if your brief asks
only about function and standalone hardware cost, use `none`.

## Decide

Answer in order and stop at the first *yes*:

1. **Is the unit an arithmetic cell (multiplier or adder) to judge on real model tensors?**
   Use `replay`. Signed 8×8 multipliers slot into the 16-lane replay core; adders and other
   widths are costed standalone (or use `none` with an exact point of your own unit).
2. **Does the unit sit inside the DRAM controller** (seeing transactions before the command
   scheduler, or raw read beats returning from DRAM)? Use `mem-ctrl`.
3. **Does the unit issue memory read requests** (gather, sparse fetch, table lookup)?
   - If it also consumes a per-call input stream and runs inside a model's forward pass over
     resident tensors (weights, KV cache): use `operator`.
   - Otherwise (reads from base address / length / side table and streams out): use
     `memory-path`.
4. **Is it a streaming stage between a producer and a consumer** (codec, quantizer, filter)
   whose throughput under gaps and back-pressure matters? Use `stream`.
5. **None of these:** use `none` (function and cost only; declare `[baseline] params =
   {DENSE = 1}` in `study.toml`).

*(Archived pre-1.0 slot manifests such as `kernel-slot` and `[seam]` are not used in new
studies; see [`docs/archived.md`](archived.md).)*

## The harnesses side by side

| Harness | Unit ports | Baseline (same wrapper) | Key metrics recorded | Card |
|---|---|---|---|---|
| `replay` | Cell `a, b -> y` (combinational or pipelined), sidecar `.toml`, and Python twin | `mul_exact` (core) / `add_exact` | Exhaustive 8×8 error + `mag_bias`, cost at `cell` / `datapath` / `core` scope, GPU task accuracy (`asp replay emu`, `asp replay eval`) | no |
| `stream` | `cfg_user`, framed `in_valid/ready/data/last`, framed `out_valid/ready/data/last` | `st_passthrough` | `in_beats_per_cycle`, `out_beats_per_cycle`, `latency_cycles`, `cycles`, stall counts | yes |
| `memory-path` | `start/done`, `cfg_*`, `req_*` (addr, beats, tag), `rsp_*`, `out_*` | `mp_passthrough` (or `[harness] baseline_job` when volume changes) | `port_efficiency`, `gbps`, `requests`, `beats_per_request`, `cycles` on calibrated HBM presets | yes |
| `operator` | `memory-path` ports + `cfg_frames`, operand table (`N_OPND = 4`), framed `256`-bit `in_*` / `out_*` | `op_passthrough` (no resident data), `[baseline] params`, or `[harness] baseline` | `bytes_read`, `requests`, `beats_per_request`, `port_efficiency`, `cycles_per_elem`, `res_active_cycles`, `preamble_cycles` (shell, `fastsim`, unit-level, or `card` via `agentsparse.runtime`) | yes |
| `mem-ctrl` | Request slot (before queue) or read slot (1 beat/cycle, fixed latency, no stall) | `mc_req_pass` / `mc_rd_pass` | `lat_mean`, `lat_p95`, `row_hit_rate`, `row_conflict_rate`, `peak_fraction`, `port_efficiency_card` | no |
| `none` | Study-defined ports | A point of your own unit (`[baseline] params`) | `function` and `cost` only | no |

## Traps, per harness

- **`replay`:** The `.sv`, `.toml` sidecar, and Python twin must agree on ports, width,
  signedness, and latency. Cell-scope synthesis wraps the cell between input/output registers,
  and those registers are included in both candidate and baseline counts.
- **`stream`:** `IN_W` and `OUT_W` are multiples of 8 (`8..1024`), one dividing the other.
  Every frame must emit at least one output beat (`out_last` ends the job).
- **`memory-path`:** Never cross a 4 KiB boundary in one request. Memory prices **requests**,
  not bytes (on the card, scattered 1-beat reads reach a port efficiency of 0.207, a loss of about 79 %: `memory_path/CALIBRATION.md` §2). If your unit expands data or merges
  streams (`output beats > read beats`), pass `--set OUT_BEATS=2` (or `4`) so the 1-beat
  default consumer does not cap it. Measure speed in `sink` mode (`drain` shares the port
  with write-back).
- **`operator`:** `IN_W = OUT_W = 256` (pack elements into 256-bit beats). If reading two
  resident operands on different HBM channels concurrently, assign distinct `req_tag` values
  or finish one before starting the other.
- **Card locking (`memory-path` / `stream` vs `operator`):** Pass `asp deploy run --lock
  <lockfile>` for `memory-path` and `stream`. Do **not** wrap `operator` card runs (`asp
  deploy run`, `agentsparse.runtime`, or `tmi eval`) in an outer `flock` on the same lock
  file — the runtime session takes the `flock` in-process (`docs/getting-started.md`).
- **`mem-ctrl`:** A readable model controller, not the U280's hard IP; claim directional
  trends against card measurements, never absolute latencies, and check timing closure before
  quoting hardware cost.

## Timed ports

Out-of-context synthesis (`asp synth`) times the paths between the unit's registers. A port
that is not registered starts or ends a path that it does not time: on 2026-11-27 a stream
unit whose inputs went straight into a carry chain and a block RAM's input passed at
+0.952 ns, and fell to +0.182 ns once its ports were given delays. So:

- every `synth_fpga` and `route_fpga` record says how its ports were timed:
  `tools.io_timing` is `untimed` (and the note says `ports untimed`), or the delays and
  their source;
- `asp synth --io-delay IN,OUT` (ns) times the ports of any study: inputs IN ns after the
  clock edge, outputs needed OUT ns before it. The record carries `params.io_delay_ns =
  "IN/OUT"`, a cost point of its own, as `--shell-io`'s do;
- `study.toml [target] io_delay_ns = [IN, OUT]` sets the same delays as the study's
  default, for `asp synth` and `asp regress` through `synth_fpga` (contract `study.md`,
  adopted 2026-11-27): a stream unit a kernel will instantiate times its ports on every run
  without repeating the option. The record is the same as with `--io-delay`, its
  `tools.io_timing` naming `study.toml [target] io_delay_ns` as the source; `--io-delay` or
  `--shell-io` on the command line overrides the key. With neither the key nor an option
  the ports are untimed and said to be. Records timed this way do not pair with the
  study's earlier untimed records (another cost point); the dossier marks a synthesis cost
  timed otherwise than the declaration, and `asp next` asks for a run at the declared
  timing while the latest record of a point is not;
- `asp synth --shell-io` stays the operator harness's: its delays (1.5 ns in, 2.2 ns out)
  were measured in an operator link. For the other harnesses no link has measured them;
  the operator figures are a stated assumption there (`--io-delay 1.5,2.2`), to be quoted
  as such;
- the cure for a port that fails with delays is a register on it (a register slice, a
  skid buffer), not a smaller delay.


## Read its interface before the contract

`asp harness describe <name>` prints a harness's ports (its baseline's, which every unit in
it shares), the parameters a study sets with their defaults, how to set them (the study's
`model/config.py` `PARAMS`, then `asp regress --regen --through mirror`), its width rules,
traffic modes and baseline. The contract's Interface section is written against it; the
starter comes after the contract.

## Set it up before writing RTL

```bash
asp new my-unit --flavor rtl --harness stream    # or inside an existing study:
asp harness init --harness stream [UNIT]         # sets [harness] in study.toml
asp regress --through sim_rtl
asp harness sim                                  # runs candidate and baseline together
```

The unit's RTL is `hw/rtl/<unit>.sv` with every `hw/rtl/<m>.sv` it instantiates, and the
files `[harness] sources` lists. `--src FILE` (repeatable) adds a file to these in the
memory-path, stream and mem-ctrl harnesses (`asp deploy` too); it never replaces them, and
a file it gives is used for the modules it defines when the file is named after the module
(`<m>.sv`), so a variant of a submodule replaces that module's `hw/rtl` file instead of
being defined twice. The operator harness takes its units' sources from the study
(`[harness]`, `[study] units`) and ignores `--src`.

`asp harness init` generates a working starter unit, golden model, testbench, and points file
(the worked example is removed by the replay, operator, stream and memory-path starters
only while `[study] top` is `sparsify_unit`; a changed module is kept with its bench; nothing is removed outside git; for `mem-ctrl`, `asp next` prints the `git rm` command to remove
it once your starter runs).

## Back-pressure check of a generated task (`asp harness stall`)

Not a landing-spot harness: a pre-link check of RTL a tool generated. C simulation of an
HLS dataflow region runs its processes one after another with unbounded streams, so a
task can pass C simulation and synthesis and still deadlock in RTL, typically when a
producer fills an internal FIFO (depth 2 by default) while it still owes another stream
its consumer needs first. `asp harness stall` runs the task's generated RTL (Vitis HLS
`syn/verilog`, a TAPA work directory's `hdl/`, or hand-written RTL with the same port
names) in a Verilator bench that needs no study:

```bash
asp harness stall proj/sol/syn/verilog --top pair_top --describe      # the streams found
asp harness stall proj/sol/syn/verilog --top pair_top \
    --stream a=a.hex --stream b=b.hex --stream out=out.hex --scalar groups=4 \
    --stall 0.3 --seed 1 --seed 2 --watchdog 2000 --out /tmp/stall_pair
```

A runnable copy on two tasks the repository ships, one that deadlocks and one that
passes, with its output: [`examples/README.md`](examples/README.md) (`examples/stall/run.sh`).

- **Streams** are found by the tools' port names (Vitis HLS `ap_fifo`
  `X_dout/X_empty_n/X_read`, `X_din/X_full_n/X_write`; AXI-Stream `X_TDATA/X_TVALID/
  X_TREADY` with its side channels; TAPA `X_s_dout/X_s_empty_n/X_s_read` with the
  `X_peek_*` copies and `X_s_din/X_s_full_n/X_s_write`), with `ap_ctrl_hs`,
  `ap_ctrl_chain` (`ap_continue` held high) or no block control, `ap_rst` or `ap_rst_n`.
  Where the naming is not recognised, `--describe` prints the description to edit and
  `--spec FILE` gives it back (format in `agentsparse/harness/stall/spec.py`). Memory-mapped
  (`m_axi`) and AXI-lite ports are out of scope: a whole kernel with its memories belongs to
  TAPA's or Vitis HLS's co-simulation.
- **Refused without a description:** a stream's occupancy inputs (Vitis HLS
  `X_num_data_valid`, `X_fifo_cap`, from `size()`/`capacity()`; the bench has no FIFO to
  read them from, so a value would be invented) and scalar results (`X` with `X_ap_vld`,
  which the bench does not compare). In a description the designer gives the values
  (`drive`) or lists such outputs as unchecked (`unused_outputs`); every task output must
  be placed. The report prints the outputs not checked (`ap_idle`, TAPA's `X_peek_read`, ...)
  and every input held at a constant.
- **Stream files** are one hexadecimal word a line, the whole port word: a TAPA stream's
  end-of-transaction bit is its top bit, an AXI-Stream word is `{TDEST, TID, TUSER, TLAST,
  TSTRB, TKEEP, TDATA}` of the side channels present, most significant first (`--describe`
  shows the order; a file whose words set no bit above TDATA gets a note in the report).
  The files are what C simulation fed each input and what it produced on each output.
  Every stream and every scalar needs one. Without block control (`ap_ctrl_none`) an
  output needs at least one expected word: nothing else would tell the end of the run.
- **What the bench does:** inputs offer their words with seeded random gaps; a word, once
  offered, is held until taken, and while none is offered the data ports carry a poison
  word (`0xdeadbeef` repeated), so a task that reads without looking at valid is caught.
  An `ap_fifo` or TAPA output writes into a modelled two-word FIFO whose reader stalls with
  the given probability: `full_n` falls only after a write fills it and rises only when the
  reader takes a word, as a real FIFO's does (a task may rely on that). An AXI-Stream
  output's `TREADY` is drawn low at random each cycle, which AXI-Stream allows. Each output
  word is compared as it arrives; one call (`ap_start` held until `ap_ready`; under
  `ap_ctrl_chain` `ap_continue` is held high). After the last expected word the run drains
  64 cycles past `ap_done` to see extra words; without block control it ends only after
  `--watchdog` quiet cycles, and a word later than that is not seen. Stall 0 runs first,
  then the given rate once per `--seed` (each stream draws its own sequence), all from one
  compiled model. Nothing is written to the current directory.
- **`--detached`**: the task is driven as TAPA drives a task invoked
  `invoke<tapa::detach>`: `ap_start` set after reset and held, `ap_done` and `ap_ready`
  unchecked (TAPA leaves them open), the run ending `--watchdog` quiet cycles after the
  last expected word as without block control. For a task exported with `asp export rtl
  --wrap tapa --detached` (`docs/export.md`): under the one-call bench it reads nothing
  (`ap_start` falls at its `ap_ready`, which it raises at once). Our exported tasks are
  checked the same way as a generated one: give the export's compile order as `RTL` and
  the task as `--top` (a frames-call task needs no option: it has `ap_ctrl_hs`).
- **ROM contents**: the `.dat` files beside the RTL (Vitis HLS's ROMs,
  read by `$readmemh` relative to the working directory) are copied into the run
  directory, over any earlier copy in a reused `--out`, and a `.dat` an earlier check left
  there that this one does not supply is removed; the record lists them under `roms`
  and hashes them with the RTL under `sources`. One name in two source directories is
  refused. (An earlier version let a reused run directory keep its first copy.)
- **`--gate IN:OUT[:K]`**: input IN's frame n + K only after output OUT's
  frame n was taken (`--frame NAME=BIT` for multi-word frames; `--gate auto` by name, indexed names too; the report's `gates:` line lists what was applied). The
  bench otherwise offers every input from its file regardless of the outputs, which hides a
  task that holds a word until the next command or reads an answer before sending its
  request (`docs/verification.md`, "Two HLS hangs only co-simulation shows").
- **An export as RTL**: an `asp export rtl` directory given as `RTL` is
  read in its compile order with its include directories, so an export that keeps its
  headers (no `--inline`) runs; `--incdir DIR` adds an include directory for other sources.
- **`--calls N`**: the stream files hold one call's words, and the task
  runs N calls back to back with no reset between, as a task on the card runs kernel
  calls (TAPA's own simulations reset per call and cannot show this). Under block control
  `ap_start` is raised again after each `ap_done`, every call's input there from the start
  (a producer that runs ahead), and at each `ap_done` every stream must have moved exactly
  that many calls' words: a call that read into the next call's input or stopped short of
  its own ends `crossed` (CALLS CROSSED), naming the call and the stream, even when the
  stream as a whole comes out right. A detached task, or one without block control, gets
  each batch after the previous one was taken and a gap of up to 64 cycles (a quarter of
  `--watchdog` at most); with `--detached` the default is 2, so a task that stops reading
  after the expected words fails (one batch let it pass). A stream whose expected words
  depend on the calls before it (a count carried across calls) is given once per call:
  `--stream t=call1.hex --stream t=call2.hex` (N files, one per call, of any lengths; a
  file given once is repeated). A task exported from a unit with a `[stream x N]` bundle
  has N FIFOs, so each element is a stream here, stalled on its own seed.
- **Ports named `X_s_*`** *(changed 2026-11-29)*: `X_s_dout/X_s_empty_n/X_s_read` (and
  `X_s_din/...`) are TAPA's stream `X` only when some stream of the top has its TAPA peek
  port (`X_peek_dout`, `X_peek`); otherwise they are the `ap_fifo` stream `X_s`, a Vitis HLS
  argument named so. A Vitis HLS function compiled inside a TAPA task now names its
  streams `gain_s` where it said `gain`: give `--stream gain_s=...`. Known limit: a TAPA
  istream array (`in_0`, `in_1`, `in_peek_0`, `in_peek_1`) reads as independent `ap_fifo`
  inputs, its peek copies not tied to their streams; write a description (`--spec`).
- **Watchdog:** no handshake on any stream and no `ap_done` for `--watchdog` cycles while
  input remains or an output word or `ap_done` is owed is a deadlock. The report names, per
  stream, the words done, the last handshake cycle and what it waits on (`ready`: the task
  does not read the offered input; `valid`: the task does not write the owed output), and
  every internal FIFO it finds by its ports (`if_full_n`, `if_empty_n`; both tools' FIFOs
  have them) with its depth and state, marking Vitis HLS's start FIFOs and scalar copies
  (`groups_c_U`) apart from data channels. A long computation between transfers needs a
  larger `--watchdog`: the default of 2,000 cycles calls a task that computes 3,000 cycles
  without a transfer (a sort of a long frame, say) a deadlock; the report and the stall
  step's record note say so. Without block control a task that ended short also reads as
  a deadlock.
- **Verdicts:** `pass`, `deadlock`, `missing` (quiet after `ap_done` with words owed),
  `crossed` (`--calls`: a call moved another call's words),
  `mismatch` (first wrong word, extra words), `unconsumed` (input left at the end),
  `timeout` (`--max-cycles`). Exit 0 when every run passed, 1 on any failure, 2 bad
  inputs, 3 Verilator absent.
- **Record:** `DIR/stall.json` (sources and stream files with their sha256, the description
  used, the FIFOs found, Verilator's version, per run its verdict, cycles from `ap_start` to
  `ap_done`, per-stream state and stall counts, FIFO states) and `DIR/stall.txt`, the text
  report. Stall counts are, for an input, the gap cycles the bench inserted and, for an
  output, the cycles its ready was low while a word was owed; both are 0 at stall 0. The
  command writes nothing into a study's `results/records.jsonl`; the study step below does.
  `--vcd` adds each run's VCD and a
  failing run's report prints the `asp trace ... --scope asp_stall_tb` command; the report's
  cycle numbers are `asp trace`'s.

- **`--producer A,B[:ORDER][@DEPTH]`**: inputs A and B (more with commas)
  come from one producer that writes them in turn with blocking writes into a channel of
  DEPTH words per stream (default 2, Vitis HLS's default stream depth), as an upstream
  task of the same dataflow region feeds them: round robin call by call (a stream skipped
  once its words of the call are out), or the order of the file ORDER (one stream name a
  word, one call's order repeated or every call's, each call's stretch holding exactly that
  call's words: an order that takes a word of the next call early is refused). The
  producer writes its next word when that stream's channel has room, and the task reads
  each channel as a FIFO; the stalls are drawn once for the producer. `@0` is a channel
  that holds no word (the next word offered only after the last was taken), stricter than
  any real channel: a deadlock there is one for channels that shallow. The report names
  the coupling and the depth (`producer:` line) and, for a failed run, how many words were
  written and which stream the producer is blocked writing, with that channel's fill; its
  other streams wait on `producer`. Independent inputs (the default) cannot show a
  deadlock that needs the coupling: a writer that cannot write the next score until the
  value channel has room while the consumer waits for scores (2026-11-29, a fresh user's
  study).
- **As a study step**: an hls study with a `[stall]` section in `study.toml`
  runs this check as the `stall` step of `asp regress`, after `hls` and before `sim_rtl`,
  on the point's generated RTL, with the words its C testbench writes
  (`hls_tb::stall_stream`, `hls_tb::stall_scalar`) and one record a point (link
  `function`, tier `sim_rtl`, harness `stall`, `deadlock_free`); a deadlock, a timeout or a
  mismatch fails the record and the regression, and `asp next` and the dossier's record
  health name it with its full FIFO. Keys and the testbench calls: study.md `[stall]`; the
  record: results.md "Stall checks".

What it does not do: prove a task free of deadlock (a seeded run finds one; it shows no
absence), size FIFOs, start its registers at anything but zero (no random initial state,
so a hang that needs one is not seen), or say anything about timing on the card. It runs
several calls with `--calls N`.
For a Vitis HLS project, run its own C/RTL co-simulation too: its deadlock detection (on by
default) found the same deadlock on the regression example and names the processes in the
cycle (an `hls` host slot, about a minute with C simulation and synthesis). This check adds
TAPA tasks, RTL without an HLS project, and seeded back-pressure on every port; the survey
of other tools is in `docs/design/hls-stall-check.md`. The
regression is `tests/test_stall_hls.py` (a two-FIFO task built with Vitis HLS: with its FIFO `fa` two
deep it deadlocks, eight deep it passes; C simulation passes both) with canned RTL in
`tests/test_stall_sim.py`. `ap_ctrl_chain` and AXI-Stream are tested on hand-written RTL
only, not on RTL Vitis HLS generated.
