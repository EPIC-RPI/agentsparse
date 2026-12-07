# Verification checks: what each one proves, and what it does not

`asp regress` shows that the RTL agrees with the golden model on the testbenches' vectors.
Four further checks attack the ways that statement can still be hollow. Each writes one
record (contract `results.md`) and prints a plain verdict. All of them run the study's
own testbenches through the flow's runner (`agentsparse.flow.rtl.run_cocotb`); none of
them is a second way to run cocotb.

| Check | Command | Record | Question it answers |
|---|---|---|---|
| Gate-level simulation | `asp gls` | `sim_gate`: `bit_exact`, `vectors`, `cycles_replayed`, `mismatched_cycles` | Does the synthesized netlist do what the RTL simulation did? |
| Mutation testing | `asp mutate` | `sim_rtl`: `mutants_total`, `mutants_killed` (+ survived, equivalent, invalid, `mutation_score`) | Would the testbenches notice if the RTL were wrong? |
| Property proof | `asp prove [module]` | none (no tier of `results.md` fits a proof); `build/<point>/prove/summary.json`, a counterexample as a VCD | Does a module keep the stream contract and its stated invariants in *every* reachable state, not only on the vectors? |
| Coverage | `asp regress --coverage` | none; `build/<point>/coverage/` (Verilator data, `verilator_coverage` report, annotated sources); each `sim_rtl` record cites its data | Which lines, toggles, branches and cover statements did the testbenches never reach? |
| Exhaustive equivalence | `asp equiv <module>` | `sim_rtl`: `bit_exact`, `vectors`, `input_bits`, `mismatches` | Does a small combinational module equal its golden function on *every* input? |
| Seeded cases | `agentsparse.verify.cases` (in a testbench) | seed in the record's `note` | Do the vectors reach scattered indices and the top bit of every register? |
| Random initial state | every simulation (`ASP_SEED`); stream payload random in reset and gaps (`flow.tb.Bench`) | seed in the record's `note` | Does the design work only because the simulator started every register at zero, or the bench held its inputs at zero? |
| Capture check (replay cells) | `asp replay characterize CELL --capture C` | none (`harness/replay/README.md`): exit code 1 on overflow or golden/capture disagreement; bias printed as a warning | Before a model-scale run: does any captured vector overflow `ACC_W`, does the golden core agree with the capture, and how much bias (signed or magnitude) builds up along whole dot products? |

## Two HLS hangs only co-simulation shows

Both hung a composed kernel in TAPA's RTL co-simulation after its software simulation, C
simulation and every task's stall-harness run had passed: they need the RTL's schedule,
and a bench that offers every input at once hides them.

- **Class 1, a stalled pipeline over commands.** A loop pipelined in stall style (the
  default, and what Vitis applies by itself to an innermost loop with no `pipeline off`)
  writes the word it read in iteration i only when iteration i+1's read can proceed: it
  holds its last output until the next input arrives. A frame loop that ends on `last` or a
  count drains at its end and is safe. A task whose outer loop over commands is so
  pipelined holds each command's result until the next command, and deadlocks when that
  command waits for the result (a done token, an answer). Fix: `#pragma HLS pipeline off`
  on the command loop (or `style=flp`), and check the HLS log's "pipeline type" line for
  that loop: TAPA turns free-running pipelines off (`-enableFreeRunPipeline=false`), and a
  study's `config_compile -pipeline_style` is not read under TAPA.
- **Class 2, a read scheduled before its request.** "Write the request, then read the
  answer" in straight-line or unrolled code: the scheduler may put the blocking read in an
  earlier FSM state than the write, or in the same state; the task then waits for the
  answer to a request it has not sent. Fix: a real dependence between the two (the read in
  a separate loop or region entered after the write, a non-blocking poll entered after it,
  or `ap_wait()` between them), then check the schedule.

The detectors, cheapest first:

- **`asp harness stall --gate IN:OUT[:K]`** offers input IN's frame n + K only after
  output OUT's frame n was taken: K 1 for a command after its done, 0 for an answer after
  its request.
  - Frames: `--frame NAME=BIT` names a frame's last bit; otherwise every word is a frame.
  - `--gate auto` pairs streams by name: `cmd`/`done`, `rsp`/`req`, `ack`/`tok`,
    `read_data`/`read_addr`, with the same index (`kv_ack_0` with `kv_tok_0`) and with
    `_in`/`_out` or a plural allowed.
  - It warns of inputs left ungated whose names look like answers (`ack`, `rsp`,
    `read_data`, ...).
  - An explicit gate on the same pair replaces auto's; the same pair given twice is
    refused.
  - The report and `stall.txt` name the gates applied (`gates: cmd->done k1 (auto);
    kv_ack_0->kv_tok_0[256] k0 (auto)`, or `gates: none`).
  - A task of either class stalls under the gate. The report names each held stream and
    the output frame it waits for ("held: kv_ack_0 frame 1 waits for kv_tok_0 frame 1;
    the task has written 0").
  - The gate is an assumption about the system, not a property of the task. K is how many
    inputs the system lets run ahead of the outputs. Framing that does not match the
    task's protocol gives a deadlock that is the gate's, not the task's: a two-word
    command gated word by word, for example.
  - Frames of a fixed count with no last bit cannot be stated yet.
  - Tests:
    - `tests/test_stall_sim.py` has one canned task of each class: each passes without the
      gate and fails with it, and its fixed form passes.
    - `tests/test_stall_hls.py` runs the decode kernel's d_qkv task before and after its
      fix, from its C-simulation vectors, when the two builds are at hand. `--gate auto`
      deadlocks the first with the acknowledgements held and passes the second; ungated,
      both pass.
- **`asp lint --hls-build DIR`** reads the build's reports, in seconds. DIR is a TAPA work
  directory, or a Vitis HLS solution, whose schedule reports are in `.autopilot/db/`.
  - **HS1** (class 1): a `*_Pipeline_*` module that stalls on an empty input at iteration
    0 and writes at a later iteration, and is its task's outer loop.
  - **HS2a** (class 2): a FIFO read in an earlier FSM state than a write before it in the
    source, reachable in one pass. A call that passes one of the module's output FIFOs
    counts as a write from its first state; a call to a pipelined loop does not.
  - **HS2b** (class 2): a FIFO write and a read of another FIFO after it in the source, in
    the same state, outside pipelined states.
  - Not reported: pairs whose predicates cannot be true together, branches, forwards, and
    a read that comes first in the source.
  - The scan says how many RTL modules and schedule reports it read. It refuses (exit 2)
    a build with no schedule report, rather than report nothing.
  - On our decode kernel's builds (not in this repository) it reports what a manual audit found, one finding a
    defect, and nothing else: three loops and the request/answer task before their fixes
    and nothing after; the same task in the task's plain Vitis HLS solution; and a test
    scaffold's lock that read its answer first.
  - Waivers: `--waivers FILE`, with `[[waiver]]` entries holding `rule`, `module`, an
    optional `where` and a `reason`, all but `where` required. `module` is the function's
    name as the finding prints it, HLS's own module name, or the task. A waiver that
    matches nothing is reported.
  - Its output on the fixture the tests use: [`examples/README.md`](examples/README.md).
- **What neither sees:**
  - The gate checks only the protocol it is given (frames and K). `auto` gates only the
    names it pairs: look at the `gates:` line and its warnings.
  - The stall harness runs one task at a time. A cycle through several tasks, each correct
    alone, is not seen.
  - HS2 sees only `ap_fifo` reads and writes inside one module's schedule. It does not see
    m_axi requests and responses, a read made inside a sub-call, or a request in one task
    answered through another.
  - HS1 keeps only a task's outer loops. That filter is what makes it usable: some 30
    frame loops of the kernel have the same RTL shape and drain.
  - A hang through an m_axi port's own handshake.
  - The scan reads one compile, and the next compile may schedule otherwise: run it again
    after every compile.

## Vitis co-simulation in `asp regress`, and its watchdog

In the hls flavor the `cosim` step comes right after `sim_rtl`: `asp regress --through
cosim` runs C simulation, csynth, the generated RTL's checks and Vitis' co-simulation, and
no Vivado step (`docs/contracts/study.md`, "CLI"). The step reopens the project csynth
built (`build/<point>/hls/proj_<top>`) and runs `cosim_design` there. A default regression
and each `asp sweep` point run it only for a study whose `study.toml` has a `[cosim]`
section (it may be empty); without one they plan the steps they planned before.

Until 2026-11-29 `cosim` came after `synth_fpga` and `route_fpga`, so `--through cosim`
also ran `prove`, `harness` and Vivado out-of-context synthesis (not place and route). A
study that relied on that now asks for synthesis with `--through synth_fpga` (declaring
`[cosim]` to keep the co-simulation in that run), and a sweep's `cycles_per_elem` and
`latency_cycles` columns stay the RTL simulation's: the co-simulation's figures are the
columns `cycles_per_elem_cosim` and `latency_cycles_cosim`.

Vitis' co-simulation keeps simulating a design that deadlocked: the clock runs on, and its
own deadlock detection does not see every hang (a one-producer dataflow variant with a
two-deep FIFO ran with no report until it was killed by hand). So the step watches it
(`agentsparse.flow.cosim_watch`):

- **Progress** is a file under the solution's `sim/` created or changed (the C
  testbench's transaction files, the compile's outputs, each finished call's outputs
  under `sim/tv/rtldatafile/`), or a new line of Vitis' output or of a log under `sim/`
  (xsim copies its output to `xsim.log` and `temp.log`). The testbench's `// RTL
  Simulation : k / N` line printed again with the same `k` (every 10,000,000 simulated
  cycles) is not progress: a deadlocked design prints it too.
- **No progress for `watchdog_s` seconds** ends the co-simulation's process group. The
  step fails with "co-simulation made no progress for N s ... a hang? run asp harness
  stall on the generated RTL"; the `cosim` record has `ok` false, `watchdog_fired` true,
  the limit (`watchdog_s`) and the calls that finished (`calls_done` of `calls`).
- **The default limit** is one call's worth of simulation, since progress comes once per
  finished call: four times csynth's worst-case latency at 1,000 simulated cycles a
  second, at least 120 s. The time spent waiting for a vendor slot does not count: the
  silence is measured from the moment the slot is held.
- **What the 120 s floor rests on, and where it may not hold.** On small designs (the
  worked example and a two- or three-task dataflow study, measured 2026-11-29 under a
  load of 10 to 16) the longest stretch with no file changing under `sim/` was 20.6 s,
  while Vitis instrumented the C testbench, and the RTL elaboration took under 4 s; Vitis'
  own output lines fill part of such a stretch. An xsim of such a design ran about 250,000
  cycles a second, so the 1,000 assumed is cautious there. Not measured: a large design,
  where one long C compile of the simulation model writes nothing under `sim/` until it
  ends, and where csynth's latency is undefined (a loop with no trip count), so the
  floor alone applies. For such a design, measure one healthy co-simulation and set
  `[cosim] watchdog_s` above its longest silence before relying on the default.
- **Long compute phases.** A design whose single call simulates for longer than that,
  with no output in between, is ended as a hang. Raise `[cosim] watchdog_s` in
  `study.toml` for it, or set it to 0 for no watchdog; `[cosim] timeout` (default 7,200
  s) is the wall limit either way.

The watchdog says that a co-simulation stopped, not why; `asp harness stall` on the
generated RTL names the full and empty FIFOs.

## Random initial state: a missing reset fails in simulation

**What it does.** Every cocotb run of the package (`asp regress`, and through it `asp gls`,
`asp mutate`, `asp sweep`; the harness and cell runners too) compiles with Verilator
`--x-initial unique --x-assign unique` and runs with `+verilator+rand+reset+2
+verilator+seed+<ASP_SEED>` (default seed 1; `agentsparse.hwtools.sim_init`). Registers,
memory words and `'x` assignments start at seeded random values instead of zero. The seed
is the one `agentsparse.verify.cases` uses and is written into every `sim_rtl` record's
`note` ("random initial state ..., sim seed N (ASP_SEED=N reproduces)"); rerun a failure
with `ASP_SEED=N asp regress`. A build directory compiled under other flags is rebuilt
(cocotb itself only rebuilds on a source change). `ASP_X_INIT=zero` restores the
zero start, to demonstrate what it hides; the record's note then says so.

**Asserting reset behaviour.** A random start alone catches a missing reset only when the
random value happens to matter. A testbench makes it deterministic with
`Bench.reset_mid_activity` (`agentsparse.flow.tb`):

```python
async def job():                       # one complete, golden-checked job
    return await _stream(dut, bench, values, threshold, stalls=stalls)

await bench.reset_mid_activity(job, after_cycles=4, idle=RESET_OUTPUTS, inputs=IDLE)
```

It starts the job, pulls `rst_n` low after `after_cycles` (choose it, and stall the
output, so state is held), stops the job's drivers, drives `inputs` idle, requires every
output in `idle` to show its reset value during reset and in the first cycle after, then
runs the job again and requires it bit-exact. Take the reset values from the golden model
(the template's `RESET_OUTPUTS`), not from the testbench. The template's rtl example does
this for `keep_filter`, `kept_counter` and `sparsify_unit`.

**What it proves.** A register whose reset is missing, or resets to the wrong value, and
which is visible at a port, fails; a memory read before it is written returns garbage
instead of zero, so a design (or a golden model) that assumed zeroed memory fails; an
`'x` that reaches an output differs from the golden. **What it does not prove.** A
register that is never observable after reset (a datapath register always overwritten
before use) can still lack a reset unnoticed: that is legitimate, and mutation testing
reports it as a survivor to justify. Verilator stays a two-state simulator: an `'x`
becomes one random value per site and seed, not an unknown that propagates.

**The inputs too.** The random start covers the design's registers, not what
the bench drives. A bench that held every input at zero while `rst_n` was low, and left the
last item's payload on a stream while its valid was low, let two kinds of fault pass: a
stage that captures its inputs in reset (the surviving mutant of `asp_mac_lanes`, its
operand stage's valid reset to 1, turned the reset-time inputs into a beat that was
invisible while they were zero; it survived under every seed and both initial-state modes)
and logic that uses a payload nobody offered. `flow.tb.Bench` therefore drives the payload
of every input stream named in `idle` (`<p>_data`, `<p>_last`, ... beside a `<p>_valid`
held low; `flow.tb.junk_inputs`) to random values in every reset cycle of `start` and
`reset_mid_activity`, restores the idle values at release, and drives random payload in a
`send` gap. Inputs outside a stream (a `clear`, a `start`, a configuration word) keep
their idle values in reset: a `clear` driven at random there does the reset's work and
hides a missing reset (measured: the histogram cell's mutant without its reset survived a
first version that scrambled every input). The values come from a generator of their own
seeded by `ASP_SEED`, so a failure reproduces with the seed and the bench's own stimulus
is unchanged; `ASP_TB_SCRAMBLE=0` or `Bench(dut, scramble=False)` turns it off, for a
demonstration only (`tests/test_tb_scramble.py`). A bench that drives its own pins
without `Bench` (`harness/operator/tb/common.py` `start`, hand-written loops in studies)
does not get this.

**The start of the simulation.** The first report said "when the random
start leaves `clk` at 0, time 0 is a rising edge"; measured (Verilator 5.050, cocotb 2.1)
it is the other way round, and the cause is Verilator's edge detection. Every module keeps
its own copy of the clock and every sensitivity list its own previous value, all started
at random; the first evaluation compares them with the top's `clk` input, and a cocotb
write at time 0 lands only after that evaluation. So when the input starts at 1, the
processes whose previous value started at 0 see a rising edge at time 0 and the others do
not (the reset bridge's checker counted it and the flop it checks did not, `spa_dot` at
`ASP_SEED=2`, so `a_follows` failed), and cocotb does not count it either: the bench's
reset loop releases the reset one period later. When the input starts at 0, the clock's
own first write makes a real edge at time 0 that every process and cocotb see. Which case a
run gets depends only on the seed and the port's name: seed 1 starts a port named `clk`
at 0 (`ASP_SEED=2, 5, 6` start it at 1).

The rule now (`flow.tb.clean_start`, called by `Bench.start`): at time 0 the bench drives
`clk` to 0 at once (`Immediate`), before the first evaluation, then starts the clock. No
process sees a phantom edge, and every run gets the real edge at time 0 that seed-1 runs
already had. **Records do not move:** every recorded `sim_rtl` run used seed 1 and a clock
named `clk` (no study bench passes `Bench(clk=...)`), which is the case the rule makes
universal. A run at another seed that started `clk` at 1 now releases the reset one cycle
earlier: absolute cycle stamps (`bench.mark` cycles) move one cycle earlier, differences
between stamps (the `cycles` metrics) do not change. The library property files that skip
two edges (`asp_rst_bridge_props`, `asp_rom_props`) are kept: they still hold for a
hand-written bench without `clean_start`. The operator benches start their own clock
(`harness/operator/tb/common.py`); they need the one call before `Clock(...)`.

**Assertions wait for the first reset edge.** Before a reset edge, registers hold random
start values: a cell reset `rst_ni` that is a synchronizer flop, a soft-reset register
(once, a checker armed by a random 0 on a unit reset in cycle 0 judged
the engine's random state). Every cocotb run of `flow.rtl.run_cocotb` binds
`asp_sim_assert_ctl` (`verify/data/`) into the module under test: Verilator's assertions
are off (`$assertoff`) from time 0 until the falling edge after the first rising edge that
samples `rst_n` low, for every assertion of the run (property files, port checkers,
vendored cells' `ASSERT` macros); the rest of that reset and the first cycle after it are
checked. A run in which no edge samples `rst_n` low says "NO ASSERTION CHECKED" in its
record note. fastsim does the same around its reset ticks (`Verilated::assertOn`), today
only in a program build (`FASTSIM_PROGRAM`); making it unconditional is a two-line change in
`harness/operator/fastsim/harness.cpp`, the operator package's file.

## Stream checkers on the ports of the module under test

The property files bind the valid/ready checkers only where an author wrote one, so a
hand-written bench that dropped `valid` before `ready` passed unless a library FIFO with a
property file sat behind the port (found in a sparse-attention study on 2026-11-24: three
of four such benches passed for days). Every simulation that `flow.rtl.run_cocotb` starts
(`asp regress` sim_rtl, `asp sim`, `asp mutate`, `asp gls`'s capture run, `asp harness sim
--level unit`) now binds, on the ports of the module the bench drives
(`agentsparse.verify.portchk`):

- `asp_stream_in_chk` on every stream it receives: the bench, as the source, must hold
  valid and the payload until ready takes the element (`m_valid_held`, `m_data_stable`);
- `asp_stream_out_chk` on every stream it drives: valid held and payload stable while
  stalled, valid low in the first cycle after reset (`a_valid_held`, `a_data_stable`,
  `a_reset_low`).

**Bundles**: a `[stream x N]` group is N streams in one packed port group
(hardware-style I2). One checker per element is bound, with the same hold, stability and
reset rules as a single stream, inside a small generated wrapper (`asp_bundle_<module>_<s>`,
instances `u_asp_port_<s>.e[k].u`): element k is bit k of the valid and ready and slice
`[k*W +: W]` of each payload port. N is the valid's width; a payload port that is not N
slices, a member whose declared range does not name N (a port every element shares:
hardware-style I4), or an N other than the parameter's value at the run's point, stops the
build at elaboration with the reason. A failure names the element: "stream checker on port stream
'l'[1] of l4_coll at 55 ns: m_valid_held". Before, such a group got one checker with a
1-bit valid and the bench did not build.

The streams are the header's `[stream]` groups (`Interfaces:` in the group grammar); for a
free-prose header, the `<s>valid` / `<s>ready` port pairs of opposite direction with the
other `<s>*` ports as payload; `Interfaces: none` binds no stream. A stream the module's own
`hw/fv/<module>_props.sv` already checks is left to that file. The clock and reset are
`study.toml [prove] clock` / `reset` (default `clk`, `rst_n`; `!rst` for an active-high
reset); a module without them gets no checker, and the note says so. A failing run names
the stream and the rule ("stream checker on port stream 'in' of ag_in at 45 ns:
m_valid_held: the bench (the stream's source) dropped valid before ready took the
element"). The record note lists the checked streams. The library's own benches
(`asp lib verify`, `harness/lib/cocotb_run.py`) do not go through this runner and get no
port checkers.

**Waivers**, in `study.toml` (a deliberate violation, or an output valid that is a wire
from an input, for which `a_reset_low` does not hold):

```toml
[sim]
stream_waivers = [
  { module = "ag_in", stream = "in", reason = "t7 offers and withdraws on purpose" },
  { module = "pass", stream = "out", check = "reset_low", reason = "out_valid is in_valid" },
]
```

`check = "reset_low"` keeps the checker and drops only that assertion. An entry without a
`reason`, or naming a stream the module does not have, is not in force, and the note says
so. Waivers in force are printed in the run's record note and in the dossier's waivers
section; a change to them stales the study's `sim_rtl` records.

## `asp regress --seeds`: the benches on several random starts

`asp regress --seeds N` (or `A-B`, `A,B,C`) runs every sim_rtl testbench once per seed
(`ASP_SEED`, which sets the simulator's random start and `Bench`'s random payload). A module
passes when every seed passes; every seed runs, and the record (one per module, as before)
says which failed (`FAILED on seed(s) 2, 5 (ASP_SEED=<seed> reproduces)`), with the first
failing seed's failures (`[ASP_SEED=2]` on the test name) and the metric `seeds`. Its
throughput metrics are the first seed's. Without `--seeds` nothing changes: one run at
`ASP_SEED`, default 1.

## `asp gls`: the netlist against the RTL

**What it does.** Synthesizes the top (Vivado `synth_design -mode out_of_context`, then
`write_verilog -mode funcsim`; yosys `synth -flatten` with `--synth yosys` or when Vivado is
absent). Runs the top's cocotb testbench on the RTL with the top wrapped so every input and
output is written down at every rising clock edge. Replays those inputs into the netlist,
one clock per sample, and compares every output on every cycle, from the cycle after the
first `rst_n` edge. Vivado netlists run in `xsim` against `unisims_ver`; yosys netlists in
Verilator.

**What a pass proves.** On exactly the testbench's vectors, the synthesized netlist is
cycle-for-cycle identical to the RTL at the top's ports, so it is bit-exact against the
golden model wherever the RTL was. It catches what RTL simulation cannot see: a construct
that simulates one way and synthesizes another (an `'x` the two-state simulator turns into
0 and synthesis treats as a don't-care, an incomplete sensitivity list, a latch), and a
synthesis tool getting a construct wrong. That last case is why it exists: the one
silicon-only failure of the 2026 case studies was a write path that synthesized wrong,
bit-exact in RTL simulation and reproduced by a gate-level simulation.

**What it does not prove.** Nothing about inputs the testbench never drove (combine it
with seeded cases). Nothing about timing: the funcsim netlist has no delays, so this is a
logic check, not a timing check (that is `asp synth`'s WNS). Nothing about place and route
or bitstream generation; the netlist is post-synthesis. Out-of-context synthesis may
optimise across the top's ports differently from a full design. The yosys path checks the
open frontend's reading of the RTL, not Vivado's.

**Limits.** Single-clock synchronous tops (rule S5); the clock port is `clk` unless
`--clock` says otherwise. A combinational top is not replayed (use `asp equiv`). The
testbench may touch only the top's ports: it runs against a wrapper, so a testbench that
peeks inside the top fails the capture run, and `asp gls` says so. The HLS flavor is not
wired. Verilator cannot run a Vivado netlist: the 2023.2 UNISIM models compare inputs
against `1'bz` (Verilator 5.050: "Unsupported: tristate in top-level IO") and use procedural
`assign`/`deassign` for the global set/reset, hence `xsim` for that netlist. Vendor IP with
encrypted models (`secureip`) is linked but was not exercised; memories and DSPs map to
UNISIM primitives that `xsim` simulates (BRAM and DSP inference was not exercised by the
studies run so far, which mapped to LUTs, carry chains and flip-flops).

**Demonstration.** `tests/fixtures/verify/sim_synth_mismatch` is a lint-clean unit whose
`case` default assigns `'x`. With the two-state zero start (`ASP_X_INIT=zero`) `asp regress`
passes it and `asp gls` fails it with both Vivado and yosys, naming the cycles and the port
(`y_q`) where the netlist differs. Under the default random initial state the `'x` takes a
random value, so the module's own testbench already fails on it in RTL simulation
(`tests/test_sim_init.py`); `asp gls` remains the check for constructs that simulate and
synthesize differently without an `'x`, and for the synthesis tool itself.

## `asp mutate`: do the testbenches notice faults?

**What it does.** Generates every single-point mutant of `hw/rtl/*.sv` (not `gen/`, not
comments, strings, preprocessor lines, port lists or declaration widths): relational
boundary swaps (`>`/`>=`, `<`/`<=` in comparisons, never the nonblocking `<=`), `==`/`!=`,
`&&`/`||`, binary `&`/`|`/`^`, `+`/`-`, off-by-one constants (not inside bit selects),
inverted `if` conditions, stuck conditions (`1'b1`, `1'b0`: stuck enables and resets),
swapped operands, a dropped `!`/`~`. Samples `--max N` of them deterministically from
`--seed`, runs each (in parallel, `-j`) through the testbenches that can see it: the
mutated module's own first, then those of the modules that instantiate it, directly or
through another (`--all-benches`: every bench; a mutated file that is no module of the tree,
a package, runs every bench too). A line is printed as each mutant finishes (`[3/12]
killed  hw/rtl/x.sv:41 ... (24.1 s)`). Before 2026-11-27 every mutant ran every bench and the
command printed nothing until it ended (a lane-group study: about ten minutes for twelve
mutants of one module). It sorts them:

- **killed**: some testbench fails or times out;
- **survived**: every testbench passes. Printed with file, line and change. This is a
  finding about the testbenches: either add a case that tells the mutant from the original,
  or record in `decisions.md` why the difference does not matter;
- **equivalent**: survived, and yosys (`equiv_simple` + `equiv_induct`) proves the mutant
  equal to the original, so no testbench could kill it;
- **invalid**: does not build under the flow's Verilator `-Wall` gate (a case overlap, a
  width error). The regression rejects it before a testbench runs, so it says nothing about
  the testbenches and is excluded from the score.

`mutation_score = killed / (killed + survived)`. The command exits 1 when anything survived.

**Not built: the unmutated pass over the selected benches only.** Every invocation first
runs every bench once on the unmutated design (it must pass, and its total time sets the
per-mutant timeout, five times it), so `--module M` still pays for benches none of its
mutants runs (a lane-group study, 2026-11-27: 15 benches each time for 2 or 3 used). Doing
less would take: sampling the mutants first, then running the union of their benches
(`_order` per mutated module); timing each bench and giving each mutant the timeout of its
own benches; and saying that the pass covered only those benches (the regression covers the
rest). A cache of the pass per design digest and bench digest under the build directory
would drop it on a repeat.

The record (`link: function`, `tier: sim_rtl`) is evidence about the testbenches, not a run
of the design, so its `ok` is true whenever the mutants ran (results contract); the
survivors are in `mutants_survived` and the note. Its `params.mutated` names the module
mutated (`--module M`) or `all`, so each module's run is a point of its own. The dossier's
audit shows one row per module: the latest run's counts and sample (`12 of 21`), and the
**survivors of every run of the module that is not stale** (a later, smaller sample with
another seed does not erase an earlier one's survivors; a survivor leaves only when a later
*record's own* mutant list shows that same mutant killed or equivalent: each run writes its
list to `build/<point>/mutate/runs/<digest>/mutants.json`, never overwritten, the record
names that directory and carries the list's `tools.mutants_sha256`, and a list whose digest
is not the record's is not read; `build/<point>/mutate/mutants.json`, rewritten by every
run, `--no-record` ones included, is for a person only, and a record written before
2026-11-27 has no list of its own, so its survivors stay). A record
written before the module was recorded is a row of its own ("module not recorded"), and is
not counted as a module. Below the table one line over every row names the survivors by
module with their states, says "every mutant killed or proved equivalent" only when no fresh
run of any row has a survivor, and names the modules no record mutated (a run over every
module covers the files its note names; when its note names none, the line says it cannot
tell). The design browser shows a module's own latest run on its page, as counts (`8
killed, 3 survived`), and adds `(+k survivor(s) in earlier runs)` when earlier fresh runs
hold survivors the latest does not.

**Survivors in decisions.md.** A survivor's state is read from one line per survivor site,
nowhere else:

```
- survivor hw/rtl/l4_acc.sv:84 [rel] `>=` -> `>`: justified: the guard is never false here
- survivor hw/rtl/l4_slice.sv:45 [const] `1'b0` -> `1'b1`: open: no bench resets mid-frame
- survivor hw/rtl/l4_xload.sv:85: open: no bench sends a header with n = 0
```

The survivor as `asp mutate` prints it (site and change), then `justified` (harmless, a
reason after it is required) or `open` (a bench gap still to close); the last line for a
survivor wins. The plain `<file>:<line>` form holds only when exactly one survivor sits at
that line. A line takes no effect on a survivor whose source line no longer holds the text
the mutant changed (the file was edited under it), and survivors come from fresh records
only, so a state does not carry over to a changed design. A survivor without such a line is
"state not recorded", whatever the prose around it says; an entry that cites the record is
said ("discussed in decisions.md"), never read as a state.
Before 2026-11-27 any citing entry that matched "justif" (`not justified` included) marked
every survivor of the record justified; on a lane-group study two open bench gaps read
"(justified)". Before that, every record shared the top's point: the latest per-module run
stood for the study. Records
written before 0.4 carry `ok: false` when anything survived; the dossier reads them the
same way.

**What it proves.** A killed mutant shows the testbenches can detect that particular
fault. A high score on a large sample is evidence the testbenches constrain the design; a
survivor is a concrete, reproducible blind spot.

**What it does not prove.** That the golden model is right (the testbenches compare against
it; a wrong golden kills mutants just as well). That faults outside the operator set are
caught (wrong structure, missing logic). A sample is a sample: `--max 0` runs all of them.
"Survived but not proven equivalent" can still be equivalent on every reachable state
(reset values of registers that are always overwritten before use are the common case);
the tool does not decide that, the researcher does.

## Declared negative controls: a planted fault that must fail

`asp mutate` samples faults; a study often also wants a few specific ones its checks must
catch (a narrowed accumulator, two lanes swapped), run through the harness or the benches
under a variant (`asp harness sim --set ACC_W=42 --variant mutant-acc42`, or `--src
hw/mutants/swap/l4_slice.sv --variant mutant-swap`). Declare each in `study.toml`:

```toml
[[negative_control]]
variant = "mutant-acc42"
why     = "a 42-bit accumulator: the rows at the accumulator bound must not be bit-exact"
params  = { ACC_W = 42 }    # optional: the planted values, as the records carry them
```

`why` is required. With `params`, only records of the variant that carry those values are
the control's; a record of the same variant at other values stays an ordinary record (a
variant name alone could hide a design variant the study really evaluates). A record of a
control is evidence about the checks, not about the design (`agentsparse.results.controls`):
it is in no failed-run count, no baseline pairing, no dossier table or answer. The control is
judged on the latest record of each of its points:

- **caught at k of N point(s)**: k of them are a *check's* failure, and fresh. A check's
  failure is a failed `function` or `behaviour` record that is one of: `bit_exact` false,
  or tests that failed a check, in a run that compared something; a formal counterexample
  (`asp prove`, `asp equiv`); a failed stall check (a deadlock, a timeout or a stream that
  did not match). A run that compared nothing never catches: a bench that did not build or
  could not read its vectors (`tests` or `vectors` 0, no `bit_exact` on an HLS `sim_c`
  record), a cocotb test that broke on a bench error: a file or OS error (a
  `TimeoutError`, a design that never answered, is a failed check), an import, name or
  syntax error (`tests_errored`); any other failure, a simulation an HDL assertion
  ended included, is a failed check. A check's failure is set beside
  the same check on the unmodified design: the latest record at the control record's point
  (`point_key`: unit, harness, workload, parameters, projection, clock, profile, kind)
  without the control's declared `params`, with the same `link` and `tier`, at the same
  study commit, that is a candidate with no variant, a measurement (not an `asp mutate`
  record), from a clean tree (not dirty), not retracted, and itself compared something.
  When that record fails the check too, the control shows nothing: `asp next` and the
  dossier say that the unmodified design fails this check too at the same point (fix or
  explain the design's check, then re-run the control). When it passed, the catch is
  confirmed; when there is none, or it failed otherwise, the catch counts, marked
  unconfirmed;
- **NOT CAUGHT**: records exist and no fresh one is a check's failure: a blocking `PROBLEM`
  step in `asp next` and `PROBLEM` in the dossier (the checks did not see the fault, or it
  was not planted). A failure of another kind (a synthesis that missed timing, a run that
  broke before any verdict) catches nothing; it is named on the control's line ("other
  failures"), in `asp next` and in the dossier's record health, so it is not hidden;
- **stale**: every point's latest record may no longer describe the design (the staleness
  rules of the design's own records): a step asks to re-run it. A control that ran on the
  design as it is and no check failed there is NOT CAUGHT, whatever an older record caught
  (the line names those older catches). A point whose latest record
  is stale (one run before a parameter change) is never in the "of N points" count: it is
  counted apart ("2 older point(s) stale (1 caught there)"), and `asp next --json` lists the
  stale catches and passes beside the fresh ones. A control's records, failed
  ones included, can be superseded with `asp results supersede` like any other;
- **not run**: no record yet (a step to run it).

The re-run and run steps print a command: the one the control's `why` names (`... (asp
harness sim --points p.json --set ACC_W=42 --variant mutant-acc42)`), else one built from
its `params` (`asp harness sim --set ... --variant ...` in a harness study, `asp regress
--through sim_rtl --set ... --variant ...` otherwise); a control with no `params` (a fault
planted with `--src`) gets no derived command, and the step says so. A run recorded under a
control's variant keeps its exit code (it did fail) and ends with one line, `asp: declared
negative control mutant-acc42: 2 of the 10 record(s) this run wrote are a check's failure,
as the control declares: it is CAUGHT here`, or `NOT CAUGHT by this run`.

A control may pass at points its fault does not reach (a narrowed accumulator is exact below
its bound), so what must hold is that some point catches it. Declaring or removing a control
changes only how records are read (`ok` and `bit_exact` are written by the run as for any
other record), so it re-reads existing records without a re-run. Undeclared, a variant's runs are
ordinary candidates, as before. Found 2026-11-27: a lane-group study's two planted faults
showed as 15 failed runs and 25 candidates without a baseline. Contract `study.md`,
`[[negative_control]]`, and `results.md`, "Declared negative controls" (adopted
2026-11-27), which also say what is not checked: that no evidence-plan answer reads a
control's variant, and which records a control planted with `--src` (a mutated file, no
parameter) has, beyond its variant name.
Tested in `tests/test_negative_controls.py`.

## `asp equiv`: every input of a small combinational module

**What it does.** For a module that yosys finds holds no state, and whose inputs total at
most `--max-bits` (default 20) bits, simulates every input combination in Verilator and
compares the outputs with the golden function named in the module's `Golden:` header (read
through `agentsparse.lint.headers`) or given with `--golden model/<file>.py::<function>`.
The golden function receives one NumPy array per input port (signed ports as signed values;
by keyword when its parameter names are the port names) and returns one array per output
port, compared modulo the port's width.

**What it proves.** The RTL equals that Python function on its whole input space: no
sampled-vector excuse. This is the check that catches a golden model and a testbench that
agree with each other while one input is wrong (the fixture `tests/fixtures/verify/comb_abs`
has such a golden model: absolute value at the element's own width, wrong only on the most
negative input; `asp equiv` finds the one input of 256).

**What it does not prove.** That the golden function is the *algorithm's* function: if the
RTL and the golden are wrong the same way, they agree. It applies only to small
combinational modules; sequential modules and wide datapaths need testbenches with seeded
cases and property proofs (`asp prove`).

## `asp prove`: properties of a module, proven

A module's properties are one file, `hw/fv/<module>_props.sv` (library modules:
`harness/lib/fv/`), of `bind` lines and, when needed, a small checker module of its own
(the template's `hw/fv/` has three). Ready-made checkers (`verify/props/`):
`asp_stream_in_chk` / `asp_stream_out_chk`, one bind line per stream (valid held and payload
stable while stalled; in a proof also a bounded acceptance under a fairness assumption on
the outputs), and `asp_stream_order_chk` for an order-preserving one-in-one-out stage (no
element lost, duplicated, reordered or created, followed with a symbolic choice of
element). `// prove: NAME=VALUE ...` lines name parameter points; a study parameter there
renders the header as `--set` would, and in a harness proof (`asp prove --harness
operator`) a harness parameter (`memory_path/model/config.py`, `operator/model/config.py`)
renders the harness headers at that point (decided 2026-11-26: a harness module may be
proven at a named, smaller point). The point is always in the proof's name
(`mp_rd_adapter [TAG_W=1,MAX_OUTSTANDING=4,RSP_FIFO_DEPTH=4]`) and in the run's
`summary.json`, so a proof at a smaller point is never read as one of the shipped header;
the property file's header says what is and is not proven at the shipped one.

`asp prove` is a thin wrapper over SymbiYosys: the design is read with `read_slang -D
FORMAL`, a reset assumption is bound in (reset in the first cycle, free afterwards), and
`abc pdr` proves or finds a counterexample; when it proves, sby's cover task must reach
every cover statement of the checkers (otherwise the verdict is `unknown`: the assumptions
may rule out every transfer); when pdr gives no verdict in `--timeout`, `abc bmc3` bounds
it to `--depth` cycles. Verdicts: `proven`, `vacuity_unchecked` (exit 3: pdr passed under
at least one assumption, but the design has no cover statement, so nothing shows the
assumptions leave any behaviour to check; add a cover of the behaviour the assertions are
about), `counterexample` (exit 1; the VCD is
`build/<point>/prove/<module>/<point>.cex.vcd`), `unknown` (exit 3: no verdict, a timeout
or a cover not reached). A proof without assumptions is `proven` without a cover: no
assumption restricts the inputs (the generated reset assumption does not count), but the
verdict says that, with no cover, whether the asserted behaviour is reachable was not
checked (an antecedent that is never true, a reset that never releases, a tied-off input
all prove). The fairness pass's assumptions count as well. `asp regress` runs it as the
`prove` step after `sim_rtl`; no property file, or a verdict other than `proven` or
`counterexample`, is a gap named `NOT PROVEN` on the verdict line. A record of an `unknown`
verdict has `ok: false` (an older one stamped `ok: true` is read as failed by the dossier),
so a proof that timed out never reads as passed.

**What a verdict rests on.** After the verdicts a run prints, per proof, its
assumptions (the property file's and those of the checkers it binds; the record counts
them, `assumptions`). Where the comment on an assumption's line names an assertion of
another module's property file (`// op_seq_step.a_busy_after_start`, or the bare label when
one other file has it), the run prints that name and that module's verdict in the same run,
as *named by comment, not checked*: nothing compares the two statements, or checks that the
named one is compiled at the point (an `ifdef`, a generate branch) or says more than
`assert (1)`, so no "discharged" count is recorded. It also lists the checker registers a
reset does not define: state of a property file or a ready-made checker that holds its
value through `!rst_n` (a one-cycle copy of a signal, or a delay line, refreshes and is not
listed; recorded as `checker_regs_unreset`), and a study or harness run names the modules
without a property file.
Each verdict is a `formal` record in the records file of the study `asp prove` runs in (the
working directory, or `-C`); `--no-record` writes none. Run in a linked git worktree of a
study (reproduced 2026-11-24: the record went into the worktree's own
`results/records.jsonl`, never into another checkout's), it says so after the run, with the
main working tree's path and the `--no-record` form for a check. Like every other build of
a study, the verify commands (`prove`, `gls`, `mutate`, `equiv`, `prove --init` at a point)
build under the study's build directory (`[build] dir`, else `ASP_BUILD_DIR`, else the
site file's `build_root`, else `<study>/build`; `agentsparse.study.build_root`).

**The same file runs in simulation.** Every regress and mutate simulation compiles the
property files of the modules it contains (the study's and the library's): an assertion
stops the simulation at the cycle it fails, and an `assume` checks whatever drives the
module (the testbench, or the parent in a composed design). Fairness, bounded acceptance
and the symbolic choice are under `ifdef FORMAL`.

**What it proves.** The stated properties, for every input sequence the assumptions allow,
at the parameter points named. Measured on the template's worked example, with faults planted that its benches had
missed: the
half-width counter (E3) has a counterexample at `COUNT_W=8` in 0.3 s and no verdict at 32
bits (the bug needs 2^16 kept elements, beyond pdr in 300 s), so a wide counter is also
proven at a narrow point; a FIFO that accepts a push when full fails `a_capacity`;
`asp_fifo` and `asp_width` are proven at two and three points in under 2 s each.

**What it does not prove.** Properties nobody wrote; the module's function beyond them
(the golden model and its benches still carry that); anything at a parameter point not
named. A child's assumptions are not re-checked when its parent is proven (each module is
proven alone; in simulation they are checked in context).

## `asp regress --coverage`

Builds every testbench with Verilator's `--coverage-line --coverage-toggle
--coverage-user`, merges the data with `verilator_coverage` and prints its design-unit
summary per module: line, toggle, branch and cover statements (those of the property
files). A line floor (90 %) is advisory: modules under it are named, nothing fails. On the
template, `kept_counter` shows 68.8 % toggle: the benches never move the counter's top
bits, which is where E3 hides.

## Seeded cases (`agentsparse.verify.cases`)

```python
from agentsparse.verify.cases import Cases

cases = Cases()                                   # seed from ASP_SEED, default 1
sets = cases.index_sets(n=N_IN, k=K)              # {"contiguous", "strided", "scattered"}
xs = cases.values(width=ACT_W, n=N_IN, signed=True)
```

`index_sets` returns, for one `(n, k)`, a contiguous run at a random offset, a strided set
with stride of at least 2 when it fits, and a uniformly scattered set. `values` returns the
edge values of a register (0, 1, all ones, the top bit alone, the extremes, alternating
patterns) followed by random values half of which have the top bit set. The seed is written
to the testbench report; the flow's runner returns it as a note, and `asp gls` and
`asp mutate` put it in their records' `note`. `ASP_SEED=<seed> asp regress` reruns a case.

**What it proves.** Nothing by itself; it makes the vectors reach the paths contiguous and
small-valued tests skip (the 2026 silicon-only bug lived in "bank offset not zero", a path
contiguous selections never take). It does not choose *which* cases matter for a design;
the testbench author still decides how many sets and which sizes to run.
