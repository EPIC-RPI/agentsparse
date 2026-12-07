# Harness interface contract

Version 1.4. Its history is at the foot of this file.

## Digest

*A reading aid, not contract text: the sections below are what the tools check, and
they win wherever this digest is shorter or differs.*

- **A harness stands in for a landing spot** nobody here can build: it supplies the
  traffic, memory and consumer around a unit, a baseline unit, and counters that turn a
  run into transferable coefficients.
- **Five harnesses:** `memory-path` (a unit on an HBM read path), `replay` (arithmetic
  cells), `stream` (a framed valid/ready stage), `operator` (stream in, resident HBM
  operands, stream out; with a host runtime) and `mem-ctrl` (a model DRAM controller);
  each has its section below.
- **A unit written to a harness interface runs unchanged** in simulation and on the card.
- **Results come in pairs:** the unit and the baseline at the same parameters and tier;
  `vs_baseline` is the headline.
- **Each harness provides** its RTL wrapper and counters, benches and environment model,
  configuration, card packaging and host where it reaches the card, and a README with
  its calibration source and known limits.
- **Shared library modules** live once in `agentsparse/harness/lib/`; no harness carries a
  private copy ("Conventions").

**Proposed, not yet adopted:** a unit's port group may be a bundle
of streams (`[stream x N]`, hardware-style I2): the stream checkers of every cocotb run
bind one checker per element, the TAPA wrap makes one FIFO per element, and `asp harness
stall` takes each element as a stream of its own, with `--calls N` (calls or batches
without a reset) and a stream file per call.

A harness is a stand-in for a landing spot the group cannot build: it supplies the traffic,
memory and consumer around a unit, a **baseline unit** for comparison, and counters that
turn a run into transferable coefficients. A unit written to a harness interface runs
unchanged in simulation and on the card.

Each harness is a package `agentsparse/harness/<package>/` (`memory_path`, `replay`,
`stream`, `operator`, `mem_ctrl`) registered under its `[harness] name` (`memory-path`,
`replay`, `stream`, `operator`, `mem-ctrl`) in `agentsparse/harness/__init__.py`. It
provides:

| Piece | Purpose |
|---|---|
| `rtl/` | wrapper, adapters, counters, baseline unit; `rtl/gen/` the header generated from `model/config.py` |
| `tb/`, `sim/` | module testbenches; the cocotb top level and the behavioural environment (memory model with calibrated constants, traffic source, consumer) |
| `model/` | `config.py` (the harness parameters, the only place they are defined) and the Python reference of the environment, for golden models and `model`-tier estimates |
| `fpga/` | kernel packaging, link configuration, build script for the site card (harnesses that reach the card) |
| `host/` | host program: loads data, runs points, checks bit-exactness on every point, prints one `RESULT {json}` line per point (harnesses that reach the card) |
| `README.md` | the interface, the counters, the calibration source, known limits |

Library modules shared by every harness (`asp_fifo`, `asp_ram_sdp`, `asp_width`) live once
in `agentsparse/harness/lib/rtl/`, with the protocol checkers in `agentsparse/harness/lib/`;
a harness carries no private copy of a library module. `asp new --harness NAME` writes the
harness's reference unit into `[harness] baseline` (`agentsparse.harness.default_baseline`:
`mp_passthrough`, `mul_exact`, `st_passthrough`, `op_passthrough`, `mc_rd_pass`).

Results from a harness always come in pairs: the unit and the baseline at the same
parameters and tier. `results.vs_baseline` is the headline.

## memory-path

A unit on the read path between a memory and a consumer: it decides what to fetch and
transforms what comes back. Landing spots: a memory-controller extension, a data-movement
engine in front of a compute array, the read side of a near-data node.

The unit speaks a request/response interface; the harness adapts it to AXI and the memory.

```
clk, rst_n

// control
start                    pulse: begin one job; cfg_* are stable from start until done
done                     pulse: job finished, all output delivered
cfg_base   [ADDR_W]      base address of the job's data
cfg_len    [LEN_W]       job length in unit-defined elements
cfg_user   [CFG_W]       unit-specific static configuration

// side table (optional): host-written descriptors, synchronous read, 1-cycle latency
tbl_addr   [TBL_AW]  ->
tbl_data   [TBL_DW]  <-

// read requests out
req_valid, req_ready
req_addr   [ADDR_W]      byte address, beat-aligned
req_beats  [BEATS_W]     beats in this request, 1..MAX_BURST
req_tag    [TAG_W]       stream tag; responses of one tag return in request order

// read data in
rsp_valid, rsp_ready
rsp_data   [BEAT_W]
rsp_tag    [TAG_W]
rsp_last                 last beat of a request

// result stream out
out_valid, out_ready
out_data   [OUT_W]
out_last                 last beat of the job
```

Widths come from the harness's parameter header (`rtl/gen/mp_params.svh`, macros `MP_*`):
`BEAT_W` 256 (default) or 512, `MAX_BURST` 16 (default) or 64, `TAG_W` 1..4 (default 2).
No request may cross a `PAGE_BYTES` (4096) boundary. **`OUT_W` is the declared consumer
width:** `OUT_W = OUT_BEATS x BEAT_W` with the harness parameter `OUT_BEATS` 1, 2 or 4
(default 1). An output beat carries `OUT_BEATS` read-beat lanes, lane 0 in the low bits; a
job's output is whole output beats (a unit that ends inside one fills the rest with zeros).
The wrapper's consumer, checksum (one fold per output beat) and counters (`out_beats`
counts output beats) work on `OUT_W`; the drain serialises each output beat into read
beats for the write-back; the kernel's `GEOMETRY` register carries log2 `OUT_BEATS` in
bits [7:6]. The harness sets how many requests may be outstanding (`MAX_OUTSTANDING`); the
unit only sees `req_ready`.

**Several streams.** A unit may issue requests on several tags (independent streams). The
responses of one tag return in request order; responses of different tags may interleave
in any order, beat by beat. Such a unit must not refuse a response for lack of buffer
(responses of all tags share one stream, so a refused one blocks the others): it reserves
the buffer for a request before issuing it (credits). The unit testbench environment and
the full-wrapper memory model interleave tags under a stated, seeded policy
(`model/tag_policy.py`: `random`, the default; `round_robin`; `starve`, one tag starved
for N cycles; a point's `rsp_policy` selects it in the full wrapper), so this is tested,
not assumed. A unit with several streams states its golden requests per tag
(`Job.tag_requests`): each tag's order is function, the order across tags is timing.
`mp_zip2` is the reference multi-stream unit (per-stream gather FIFOs and credits).

**Baseline `mp_passthrough`:** issues maximum-length sequential requests over `cfg_len`
beats from `cfg_base` and forwards the beats unchanged, `OUT_BEATS` to an output beat. By
default a unit's baseline run is the pass-through of the same output volume. A unit that
changes the volume (expands, compresses, merges streams) states its baseline:
`[harness] baseline_job = "model/<file>.py::<function>"` returns the pass-through job that
stands for what the consumer would have had to read without the unit (the same delivered
information, not the same bytes); it is recorded with the unit's params plus
`baseline_job`, so `vs_baseline` pairs the two.

**Counters** (in the wrapper, never in the unit): busy cycles, requests issued, beats
requested, beats delivered, cycles with `req_valid && !req_ready`, cycles with
`rsp_valid && !rsp_ready`, output beats, cycles with `out_valid && !out_ready`, the sum and
maximum of read requests outstanding at the memory (`occ_sum`, `occ_max`), and an
order-sensitive checksum of the output stream.

**Coefficients derived:** `port_efficiency` (beats delivered per busy cycle),
`beats_per_request`, `requests`, `gbps`, and the unit-over-baseline ratio of each.

**Consumer modes:** `sink` (always ready, checksum only), `drain` (output copied back to the
host for bit-exact comparison), `throttled` (ready follows a pattern, to model a narrower
consumer).

**What `bit_exact` establishes.** In `drain` mode: the output region read back equals the
golden output byte for byte, and the checksum and the deterministic counters agree. In
`sink` and `throttled` mode on the card: **checksum-equal only**: the XOR-folded Fletcher-64
of the output and the counters equal the golden ones; the output itself is not compared,
and the checksum cannot see 32-bit words swapped inside a beat, 64-bit halves swapped, or
the same bit flipped in two words of a beat (`memory_path/model/checksum.py`). The same
holds for the stream harness's unit-side checksum. In simulation every output beat is
compared with the golden output as well, in every mode. Each record says which in its note
(`bit_exact: ...`, from the result's `bit_exact_basis`).

**What the kernel simulations check** (memory-path and stream, `sim/test_mp_krnl.py`):
besides the golden checksum and counters, the full output stream, the counters against the
bench's own count of the handshakes at the unit's ports, writes only inside the output
region (a drain; any write in sink or throttled mode fails), output never written reads as
POISON (not zero), STATUS idle only once every write is acknowledged, and the protocol
monitors on every AXI, AXI-Lite and unit stream (`protocol_violations`; a record with any is
not `ok`). The write side is ideal unless a `write` setting is given (`env.WRITE_KEYS`: the
operator shell's back-pressure, B latency and commit-on-B); recorded cycle counts ran on
the ideal write side, the tests run the stressed one, and a test resets the kernel in
mid-job and checks that the jobs after it are exact.

**Where a simulation builds.** In a study, each `asp harness sim` run (memory-path, stream,
mem-ctrl) builds in a directory of its own, `<build>/sim/harness-<name>/runs/<time>-<pid>-<hex>/`
under the study's build directory (`[build] dir`, else `$ASP_BUILD_DIR`, else `build/`), so
two runs at once (`asp regress` runs steps in parallel) never write each other's spec or
results. Each run compiles its own model there. When the run passes, its compiled models
(`sim_build_*`) are removed and the small files its records cite (spec, results, generated
top and headers) stay; when it fails, everything stays to look at. The `runs/` directories
are never pruned: records cite them; remove old ones by hand when nothing cites them.
`--build-dir DIR` puts everything of a run in `DIR` and removes nothing; outside a study a
temporary directory is used and removed when the run passed.

**Known limit: no compiled-model reuse (not built).** Every run compiles afresh, about 46 s
per run on a three-unit stream study. A shared compiled-model cache would save that, but
only if its key covers everything the compile read: every header reachable through each
include directory, recursively (the vendored cells include `"axi/typedef.svh"` and
`"common_cells/assertions.svh"` from subdirectories), or better the compiler's own
dependency file; the tool versions (Verilator, cocotb, the C++ compiler); and the build
options (waves, the random-initial-state flags). Its lock must be held by the process that
compiles, not by the Python process that starts it (a killed caller must not leave a
second compile free to run in the same directory), and a model that failed to build must
be invalidated. A first attempt (found in review) missed several of these and
was taken out.

**Kernel reset.** The memory-path kernel (and the stream kernel built on it) requires
`ap_rst_n` to come with the reset of the AXI interconnect its master is on, as a Vitis
kernel reset does: the wrapper synchronizes `ap_rst_n` in two stages, so for two cycles
after it falls the master is not held inactive (a compliance gap at reset entry, harmless
when the interconnect is reset with it). The simulations reset the memory model with the
kernel's synchronized reset; they do not model a kernel reset under a live interconnect.

**Simulation model.** The AXI read memory with the measured constants of the site card
(`agentsparse.hwtools.sim.AxiReadMemory.PRESETS`). The default preset is
**`hbm_u280_banks2`**; `asp harness sim --memory PRESET` or `ASP_MP_MEMORY` picks
`hbm_u280_banks` or `hbm_u280`. The presets differ in what they know of the DRAM:
`hbm_u280` the port only (one fixed round trip, no banks; it overstates every bank-bound
access by up to 2.9x), `hbm_u280_banks` adds the DRAM's banks (16 banks of 1 KiB pages,
row cycle, same-row saving), `hbm_u280_banks2` adds the longer busy time of a re-opened
bank for long requests. Held out from every fit, on the site card's 114 sink points of
both bitstreams, the mean |simulation / card - 1| is 0.043 under `hbm_u280_banks2`, 0.047
under `hbm_u280_banks` and 0.191 under `hbm_u280`. No preset models streams that start on
the same bank (`asp harness sim` warns under every preset), and all are 10-20 %
pessimistic at small credits. A simulation run must be long enough for the request queue
to reach steady state, or it measures the ramp.

**The preset is part of a record's point.** `memory_path.sim.memory.selected_preset()`
(`ASP_MP_MEMORY`, else the default) is what every simulation on the HBM model runs on: the
memory-path and stream kernel simulations and the operator harness's kernel simulation
(hence the runtime's `sim` backend). Every record of the HBM memory model (a `behaviour`
record of `memory-path`, `stream` or `operator` at `sim_rtl`, or at `model` priced by
`hbm_pricing`) names its preset in `params.memory`; the `model` record's pricing profile is
named in `tools.estimator` (`hbm_pricing:axi3_hbm_pc_256_banks2` under the default). The
preset never appears in `variant`. A candidate pairs only with a baseline of the same
preset; card (`fpga`) records carry no preset, and `results.fidelity` pairs a lower tier's
`memory` points with the card's. Records written without `params.memory` are read under
the legacy rule of results.md (the then default `hbm_u280`, or the preset their variant
named). The mem-ctrl harness has its own DRAM timing sets and no memory preset.

**Card runs and the parameters a record names** (amended 2026-11-25, after a review).
`asp deploy run` of the memory-path and stream harnesses runs and records with the
`build.json` beside the bitstream that runs (`--xclbin`, else the build directory's);
a `--build-dir` that is not that bitstream's directory and holds another `build.json` is
an error, and so is a bitstream that is not the one its `build.json` describes (the
`xclbin.sha256` the link writes beside it since this date, else the `xclbin` path of an
unmoved build directory). The slice sweep's card runner (`memory_path/slices/run.py
card`) follows the same rules and keeps the identity in its rows. Every card record names what ran with the identity of results.md "Card runs"
(`results.card_identity`): the bitstream's sha256 and its UUID read from the binary, the
run's start against `link_finished.txt`, the UUID the card held while the point's card
host still had it open (`RESULT` keys `started`, `loaded`; a host that does not say is
IDENTITY UNVERIFIED), and for the study's own unit `unit_matches_bitstream` against the
build's `study_units` / `unit_params` (written by `asp deploy build` since this date;
older builds: `unknown`). A run under XRT's emulator (`XCL_EMULATION_MODE` set) is
refused before anything runs (`asp deploy run` of every harness, the slice runner, and
every card session of the runtime (`runtime.card`: program runs, engine runs, scenarios)
and `asp xclbin run`: `results.card_identity.emulation_refusal`). A run's `params` name every harness parameter it did not
take at its default (`MAX_OUTSTANDING`, the FIFO depths, `TAG_W`, `CLK_MHZ`, the stream's
`CFG_W`, ...); a run at the defaults has the point it had before. Stream kernel
simulations (card points) record at `sim_rtl` with the preset they ran on; a study
parameter in `--set` of a stream-kernel command is refused (the kernel is generated at the
study's committed header). `asp deploy cost` records carry the build's study parameters.

## replay

A fixed small datapath with a swappable arithmetic cell, fed by captured vectors. It answers
function and cost for an arithmetic unit on real data without a streaming system.

Cell contract (two forms):

```
// combinational cell
module <cell> #(
  parameter  int W     = 8,
  localparam int OUT_W = 2 * W        // the result width the sidecar states
) (
  input  logic [W-1:0]     a, b,
  output logic [OUT_W-1:0] y
);

// pipelined cell: LATENCY is a localparam stated in the header
module <cell> #(parameter int W = 8, localparam int OUT_W = 2 * W) (
  input  logic clk, rst_n,
  input  logic in_valid,
  input  logic [W-1:0]     a, b,
  output logic out_valid,
  output logic [OUT_W-1:0] y
);
```

A cell may have further module parameters (cell parameters, such as `K` low columns or a
correction flag); the harness sets them per run (`#(.W(W), .K(6))` in its generated
wrapper and in the out-of-context wrappers, `-G` in the cell testbench).

Every cell ships with a bit-accurate Python twin `numerical(a, b, **params)` (NumPy,
vectorized), a sidecar naming the operation, widths and latency, and an error report,
exhaustive when the operand bits sum to at most 16 (8x8), sampled above that: `error_rate`,
`med` (mean error distance), `nmed`, `mred` (mean relative error distance), `wce`
(worst-case error), `bias`, `mag_bias` (mean |y| - |exact|) and `mag_bias_rel`.

- **Sidecar** `<cell>.toml` beside `<cell>.sv`, with the fields `name` (= module name =
  file stem), `op` (`mul` or `add`), `class` (the library uses `exact` and `approximate`;
  `exact` is a claim the tools check: at 8x8 and below the drift check refuses an `exact`
  cell whose twin differs from the exact operation on any input pair, and only such a cell
  takes the injector's exact path; above 8x8 the check draws 2**20 uniform pairs and every
  pair of corner values (`cells.exactness`), which finds errors only where they are more
  frequent than about one pair in 2**20 and bounds nothing below that, so a wider cell
  labelled `exact` is never taken as exact: it is evaluated on its own twin and its record
  says so),
  `signed` (bool), `widths = {a, b, y}` (operand and result bits; `a` and `b` equal the
  module's `W`, `y` its `OUT_W`), `latency` (0 = combinational, else the module's
  `LATENCY`), `twin` (`"module:function"`), `description`, `source` (where the design
  comes from), and optionally `references` (list), `[params]` (cell parameters with their
  defaults) and `params_from` (below). The first nine are required. The drift check
  (`cells.check`, run before any replay) refuses a cell whose module, sidecar and twin
  disagree: names, widths, latency and port shape, parameter defaults, and the twin's
  `NAME`, `W_A`, `W_B`, `W_Y` when it defines them.
- **Cell parameters.** `[params]` lists the cell's parameters with their defaults. An entry
  that is also a `parameter int` of the module (other than `W`) is *settable*; any other
  entry is a fixed constant of the cell (recorded, never passed). Every module parameter
  other than `W` must be listed, and a numeric or `` `MACRO `` default (resolved from the
  headers in `gen/` beside the RTL) must equal the sidecar's. A settable parameter's value
  is an integer and comes from the run's parameter set: in a study, the effective
  `config.PARAMS` (with `--set`, `ASP_PARAMS`, `derive()`), one set per `--grid` point; the
  optional sidecar table `params_from = {C = "C_SM"}` reads a settable parameter under
  another name. The value is passed to the module, to the twin as a keyword, and into the
  `params` of every record of that cell (cell, datapath, core and model scopes), so
  queries group by it.
- **Twin signature** (same as bridge.md): `numerical(a, b, **params)` takes signed int64
  arrays holding the operand values, and the settable parameters as keywords of the same
  names, and returns the cell's output as signed int64 arrays of the same shape, inside
  the `y` width. A cell without settable parameters is called `numerical(a, b)`.
- **Twin import** (one convention, same as bridge.md): `twin = "module:function"` with a
  dotted module path, imported with the enclosing study's `model/` directory and the
  sidecar's own directory first on the import path (`twin = "my_cell:numerical"` for
  `model/my_cell.py`; a library twin is a package module,
  `agentsparse.harness.cells.model.mul_trunc6:numerical`). The injector is given the same
  module and directories (`cells.twin_import`, `asp replay eval`). An older sidecar's
  `"file.py:function"` (relative to the sidecar) still loads and is turned into the module
  form for the injector.
- **Cell-alone cost** is measured between registers: the cell sits between an input and an
  output register in an out-of-context wrapper, so timing sees register-to-register paths
  (a bare combinational cell has none); those registers are included in the LUT, FF and
  area numbers.

The core, `replay_core`, is a multiply-accumulate lane array computing dot products of
captured activation rows against captured weight rows: `replay_datapath` (`LANES` cells,
default 16; each chunk of `LANES` products summed exactly, `replay_lanes` and
`replay_reduce`), the harness library's `asp_ram_sdp` memories and `replay_ctrl`. Chunk
sums are accumulated in order into `ACC_W` bits (default 32). **Baseline:** the exact
cell of the same operation (`mul_exact`, `add_exact`), or the study's
`[harness] baseline`, run once per call and recorded once per candidate parameter point it
stands for, with that point's parameters. Output is compared bit-exactly against the
golden model built from the twin, and the accuracy consequence is evaluated through the
injector with the same twin (`asp replay eval`).

**Core parameters.** `ACC_W`, `LANES` and the RAM sizes (`ACT_AW`, `WT_AW`, `RES_AW`;
`config.CORE_SETTABLE`) are set per run (`asp replay run|eval --set ACC_W=20`, `--grid`);
a name the study's `config.py` does not define goes to the core. At or above
`ACC_EXACT_W = SUM_W + ACT_AW` (26 at the defaults: the exact sum of the longest row the
core accepts) no add can overflow and the RTL builds a plain adder; below it every add of
a chunk sum into the accumulator saturates to the `ACC_W` range (`replay_reduce.sv`,
`g_sat`). The golden model saturates at the same add and in the same order (chunk 0
first, `model/replay.py::accumulate`), and the same golden model runs in the model's
forward pass: `asp replay eval --unit agentsparse.harness.replay.model.replay:matvec`
(bridge.md, "Unit golden model"). A core parameter on the cell path (`asp replay eval
--cell` without `--unit`) is refused: the injector's cell path accumulates exactly.

**Cost scopes** (`params.SCOPE`): `cell` (the cell between input and output registers),
`datapath` (`replay_datapath`: the lanes and the reduction, no RAMs, no control) and `core`
(`replay_core`, RAMs included); the datapath and core scopes apply to `mul` cells. `asp
replay run --through STEP` runs the steps cheapest first up to `STEP`: `model` (golden
model), `sim` (simulation), `synth` (Vivado out-of-context synthesis, `synth_fpga`),
`impl` (Vivado place and route, `route_fpga`), `asic` (ASAP7 pre-layout, yosys + OpenSTA,
`synth_asic`) and `asic-route` (OpenROAD post-route, `agentsparse.asic.route`,
`route_asic`), with the same `params` at every tier. Several cells per `asp replay run`
run with the baseline once.

**Study keys** (`[harness]` with `name = "replay"`): `baseline` (a library cell name or a
sidecar path), `cell` (sidecar path, the default `--cell`), `capture` (the default
`--capture`), `eval_model`, `eval_include` (list of target globs), `eval_task`,
`eval_limit`, `eval_max_length` (defaults of `asp replay eval`).

**`asp replay eval`** puts the cell on every included target by default (`--layers`
narrows it; bridge.md, "Accuracy of the design actually built"), forwards `--cell-mode`
(`auto`, `table`, `gather`, `direct`), `--check-rows` and `--stream-stats` to the injector,
cites `<label>.stream.json` in `artifacts` and records the sizing metrics (results.md).
`--dry-run` writes nothing (no specification files, no directory) and prints the
specifications instead. Each result document is `<label>-<key>.json`, `<key>` eight hex
digits of the specification and the run's configuration (model, task, limit, context,
targets, layers, extra injector arguments); the exact baseline's is
`<baseline>-exact-<key>.json`. A document of that name that already exists is never
overwritten (records may cite it): the run writes `<label>-2.json` and says so. Records
state the scoring precision as the injector's own record block does: the workload ends
`:logprob=<dtype>` when the document's `_run_meta.softmax_dtype` names one (not `model`),
`tools.logprob` repeats it, and the other tool names are the injector's
(`torch_model_injector`, `torch`, `transformers`, `lm_eval`).

**Records name the module:** `unit` is the cell's module for the cell and model scopes,
`replay_datapath` and `replay_core` for theirs, in a study too.

**Catalogue.** `asp replay cells` lists the library and runs the drift check; `--errors`,
`--records FILE` and `--markdown` print `cells.catalogue` (error metrics; cost from the
library's `catalogue.jsonl` or the given records). `asp replay characterize [CELL] [--set
NAME=VALUE]` prints one cell's error report (CELL defaults to `[harness] cell`; inside a study
the cell is bound to the study's effective `config.PARAMS` with `--set` on top, and the
output names the bound parameters); a cell that fails the drift check exits 2. With
`--capture C` it adds the capture check (`run.capture_check`) on every captured row
(`--rows N`: the first N, said in the verdict): exit code 1 when a vector saturates at
`ACC_W` or the exact golden core disagrees with the capture's `output_int`; drift and gain
(`dot_bias_rel`, `dot_gain_rel`) beyond 0.01 are warnings with exit code 0, failures with
`--strict` or an explicit `--tol`. It writes no record.

## stream

A plain dataflow unit between a producer and a consumer (a codec, a scaler, a selector, a
filter in a pipeline, a stage on a chiplet link). The harness supplies the traffic source,
the consumer and a registered pass-through baseline; the unit sees two framed streams.

```
clk, rst_n
cfg_user  [CFG_W]        unit-specific static configuration, stable for a frame
in_valid, in_ready       input stream
in_data   [IN_W]
in_last                  last word of the frame
out_valid, out_ready     output stream
out_data  [OUT_W]
out_last                 last word of the frame's output
```

Widths come from the harness header (`ST_IN_W`, `ST_OUT_W`, `ST_CFG_W`): `IN_W` and `OUT_W`
are independent multiples of 8 (8..1024), one dividing the other. In a study they are the
harness defaults, then the study's own `model/config.py` values for those names, then
`--set`. A job is one frame; it ends with the `out_last` handshake (so at least one output
word), and frames do not overlap. The unit has no SV parameters; its golden model provides
`job(point, p) -> StreamJob` (input frame, `cfg_user`, expected output frame).

**Baseline `st_passthrough`:** a registered skid stage (`in_ready` a register, one word per
cycle) followed by the library's `asp_width` re-cutting `IN_W` to `OUT_W` (a partial packed
word zero-filled). A unit's baseline run is the same input frame through it under the same
traffic, recorded with the same params. It gives `IN_W / OUT_W` output words per input beat
(one per `OUT_W / IN_W` input beats). A unit that gives a different number per input beat (a
reducer, a histogram, a filter, a unit whose `OUT_W` was padded to divide `IN_W`) is not
compared like for like by the beats-per-cycle ratios: the baseline's input rate is then set
by its own output volume. `asp harness sim` and the dossier say so where it applies, with the
output beats and cycles per input beat of each (`harness.stream.records.volume_caveat`); such
a study compares cycles per input beat (1 is the full input rate) and says in its contract
what the baseline stands for. The stream harness has no `baseline_job` (memory-path's
stated baseline): a pass-through of the unit's output volume would read another input frame,
so it would not be like for like either.

**Counters** (in the wrapper, never in the unit): busy cycles (start through the `out_last`
handshake), input beats, output beats, cycles with `in_valid && !in_ready`, cycles with
`out_valid && !out_ready`, cycles from the first input handshake to the first output
handshake, and an order-sensitive checksum of the output (32-bit fold, Fletcher sums).

**Coefficients derived:** `in_beats_per_cycle`, `out_beats_per_cycle`, `latency_cycles`,
`cycles`, and the unit-over-baseline ratio of each.

**Traffic.** Source modes `full`, `pattern` (32-bit pattern of the cycles a new word may be
offered), `random` (seeded probability); an offered word is held until taken. The data are
seeded words or a captured tensor through `bridge` (integer arrays, or quantized with the
shared specification). Consumer modes `sink` (always ready), `throttled` (32-bit ready
pattern), `check` (seeded random ready). Output is compared word for word with the golden
model in every mode.

**Card path.** The stream kernel is the memory-path kernel with one slot per stream unit
(`st_mp_feed`: the memory-path pass-through reads the frame, `asp_width` re-cuts it to
`IN_W` and the unit's output to read beats); memory-path simulation (on the memory-path
preset, recorded in `params.memory`), host and records apply unchanged with the slot job
builder `stream.host.protocol::slot_job`. `asp harness init|sim` and `asp deploy
build|status|run|cost` dispatch on `[harness] name = "stream"`.

**Protocol checkers** (`harness/lib/protocol.py`, attached by `harness/lib/monitor.py`;
simulation only, a cocotb monitor twin): valid/ready (V1 valid held until a transfer, V2
payload and V3 `last` stable while stalled); memory-path request/response (R1 response only
on a tag with a request outstanding, R2 `rsp_last` on the `req_beats`-th beat of the tag's
oldest request, R3 `req_beats` 1..`MAX_BURST`, R4 no page crossing, R5 data in request
order given the memory image); FIFO (F1 overflow, F2 underflow, F3 order, F4 `count`, F5 a
refused push into a credit FIFO). Every harness testbench attaches them; a study testbench
attaches them in one line (`attach(dut, streams=["in", "out"])`). These cocotb monitors
take one stream each; a bundle (`[stream x N]`) is checked by the bound port checkers of
every run, one per element (2026-11-27; `docs/verification.md`).

## kernel-slot

The compute-unit slot of the attention accelerator from the 2026 case studies (control over
AXI-Lite, memory over AXI masters on high-bandwidth-memory channels). Kept as one harness
among others, described by an architecture manifest (`arch.json`, study.toml `[seam]`);
the seam check applies only here.

## operator

A dataflow unit called from a model's forward pass (design note
`docs/design/operator-slot.md`): per **call** the shell streams the call's input frames
into the unit, the unit reads resident operands (weights, a bias, keys and values) through
the memory-path request port, and the shell writes the unit's output frames to an output
region. One operator definition runs on three interchangeable backends (`golden`, `sim`,
`card`) with the same integer results, bit for bit (`agentsparse.runtime`).

```
clk, rst_n
start, done                      one pulse each per call
cfg_user       [CFG_W]           static per call
cfg_frames     [32]              input frames in this call
cfg_opnd_base  [N_OPND*ADDR_W]   operand table: entry k at [k*ADDR_W +: ADDR_W]
cfg_opnd_bytes [N_OPND*32]       entry 0 = the stream operand, 1.. = resident operands
in_valid, in_ready, in_data [IN_W], in_last     input stream (in_last ends a frame)
req_valid, req_ready, req_addr, req_beats, req_tag      resident reads (memory-path rules)
rsp_valid, rsp_ready, rsp_data [BEAT_W], rsp_tag, rsp_last
out_valid, out_ready, out_data [OUT_W], out_last        one output frame per input frame
```

`IN_W = OUT_W = BEAT_W` (256) in this version (the slot fixes `OUT_BEATS = 1`); `N_OPND` 4;
no side table and no SV parameters in a unit. A unit addresses resident operands
absolutely (`req_addr` from `cfg_opnd_base[k]`); the platform's HBM switch routes each
request to the pseudo-channel holding it (all three masters are linked to one HBM range,
`HBM[0:7]`). One AXI ID's responses are in order only within one region: a unit reading
two operands that may sit on different channels uses one tag per operand or completes one
before the other (a fence). One stream operand (`N_STREAM` = 1): a second input stream is
the seam left open.

**Shell.** The feeder (`op_feed`, the memory-path pass-through reader) reads operand 0 on
its own master and marks `in_last` every `FRAME_BYTES`; the unit's reads go through a
memory-path read adapter on a second master; the output passes `op_out_gate` (beats beyond
the output region's `OUT_BYTES` are dropped, never written) to the memory-path drain on a
third. Per call the host writes only the configuration words that changed, START, polls
STATUS until its call count advances and busy is low, and reads RESULT (bytes produced).
Every call is checked: RESULT equals frames x output frame bytes and the feeder is idle
(the unit consumed its whole input), or the call raises.

**Baselines.** `op_passthrough` (unit 0 of every operator kernel: input frames out
unchanged, no resident reads, the shell's own movement) is a comparison baseline only for
a unit with no resident operand. A unit that reads resident operands states its dense
baseline, in this order of precedence: a point's `baseline_params` (the same unit at those
parameters); `study.toml [baseline] params` (the same unit at a dense point, `"@NAME"`
taking the candidate's value, as for `asp regress`; `variant` labels it); or `[harness]
baseline` naming another unit (a dense reference unit of the study or the package, run on
the same operands). `asp harness sim` and `asp deploy run` refuse `with_baseline` against
the pass-through for a unit with resident operands (exit status 2, naming the two ways to
state one): it reads nothing, so it is no traffic baseline. A baseline run is recorded with
the candidate's params, so the pair matches.

**Counters** (in the shell): two memory-path counter sets, the resident port with the
output stream (`busy_cycles`, `res_requests`, `res_beats_requested`, `res_beats_delivered`,
request and response stalls, `out_beats`, `out_stall_cycles`, `res_occ_sum`,
`res_occ_max`) and the feeder's port with the input stream (`in_*`, `in_beats`,
`in_stall_cycles`), the output checksum, and `res_active_cycles` (cycles with the resident
port in use: a read outstanding, ARVALID or RVALID; appended after the checksum, MAGIC
"OPS2"), so resident port efficiency can be taken over the active cycles as well as over
the call; read only on request.

**Behaviour metrics** (link `behaviour`; the names `asp project` and the dossier read):
`bit_exact`, `elems` (logical items of the call: the workload hook's, else its frames),
`cycles` (`busy_cycles`), `cycles_per_elem`, `bytes_read` (`res_beats_delivered x
BEAT_BYTES`), `useful_bytes` (resident bytes the result depends on: the workload hook's,
else every resident operand's), `requests` (`res_requests`), `beats_per_request`,
`port_efficiency` (`res_beats_delivered / busy_cycles`, unit `fraction`), `gbps`,
`occ_mean`, `occ_max`, `res_active_cycles`, `active_port_efficiency`
(`res_beats_delivered / res_active_cycles`, `fraction`), `preamble_cycles` (`busy_cycles
- res_active_cycles`, the call's cycles with the resident port idle: a selector's pass,
the drain) and the stream counts `in_bytes`, `out_bytes`, `in_beats`, `out_beats`,
`in_stall_cycles`, `out_stall_cycles`; at tier `fpga` also `time_us` (busy cycles at the
link's achieved clock) and the `wall_*` split. A bitstream without `res_active_cycles`
(MAGIC "OPS1") records the others.

**Unit environment** (`agentsparse.harness.operator.tb.common`). One cocotb environment
drives a module with (some of) the slot's ports, for the harness's testbenches and every
study's: `OperatorUnitEnv` (one clocked loop; inputs written after the falling edge by
default, handshakes decided at `ReadOnly`) with a `StreamSource` on `in_*` (gaps with
probability `p_in`, held until taken), a memory on `req_*`/`rsp_*` (`FixedMemory`:
fixed or seeded random latency, ready gaps, an outstanding cap, per-tag order;
`OperandMemory`: one `AxiReadMemory` preset per operand region, the card's pseudo-channel
model with its 17-request cap, default the selected preset), a sink with probability
`p_out` on `out_*`, neighbour RAMs (`Ram`) and hooks; `env.call(...)` runs one call,
`env.attach_monitors()` puts the stream and request/response rules on the module's ports
(stepped by the loop at its settled point). The loop counts `active_cycles` (a read
outstanding, `req_valid` or `rsp_valid`), the unit-level twin of `res_active_cycles`, and
`report_traffic(env, cycles, elems=...)` reports a call's behaviour metrics (above, the
counts per item with `per_elem`; `cycles` and `elems` stay the call's) to the flow and,
under `asp harness sim --level unit`, to the harness. Each `env.call` counts its memory
traffic and `active_cycles` from zero. A testbench that reports more than once gets
`cycles`, `elems` and `vectors` added, `cycles_per_elem` recomputed from the added counts,
`latency_cycles` the largest, a metric whose calls declare its fold added (`"sum"`,
never for a ratio's unit), the largest or smallest call's (`"max"`, `"min"`: an error
metric folds by `"max"`) or weight-averaged (`("mean", weight)`, a finite weight >= 0; a
declaration is otherwise trusted as declared), and every other metric only when its calls agree
(exactly; NaN agrees with NaN, a bare value with the same value and a unit); a metric whose
calls disagree is refused (report it once, or declare its fold), and so is a call that
gives `cycles` or `elems` without the other when any call gives `elems` (a count with no
rate is `vectors`): the bench's run fails and no record is written (`flow.tb.fold`,
`docs/testbench.md`). `report_traffic` declares its metrics' folds: the counts
(`bytes_read`, `requests`, `res_active_cycles`, `preamble_cycles`) add, or with
`per_elem` are weighted by each call's items, and each ratio is weighted by its
denominator (`beats_per_request` by the requests, `port_efficiency` by the cycles,
`active_port_efficiency` by the active cycles), so the record holds the summed beats over
the summed denominator. Amended 2026-11-27: before, every other metric was taken from the
last report. `SlotEnv`, `Env`, `Source` and `CardMemory` remain as earlier names.

**Operand signature** (`harness/operator/units`): each unit lists its operands in call
order with name, role (`stream`, `resident`, `out`), operand-table entry (`opnd`), dtype
(or a choice, `"int8|int16"`), shape and layout, and the import path of its golden
function (`"golden": "module:function"`, called `function(*operands, **params)`). A shape
entry is an integer, a unit parameter (or a name the unit's `derive` adds), a free symbol
bound by the call's operands and checked for consistency across them (`frames`, bound by
the stream), or a product (`"16*n_blk"`). Layouts: `row` (C order; a stream or output is
cut into frames, each padded to whole beats) and `column` (column-major, each column padded
to whole beats). An operand marked `"optional": true` may be left out (its table entry is
then base 0, 0 bytes). `sess.call` checks operands against the signature.

**A study's unit** (`units.from_study`). Its RTL is the instantiation closure of
`hw/rtl/<unit>.sv` (each `hw/rtl/<m>.sv` it instantiates, directly or not; siblings are
left out) plus `[harness] sources` and the library modules it uses. Its descriptor is
`model/<unit>.py` (or the file `[harness.operator.<unit>] descriptor` names): `SIGNATURE`,
`cfg_user(params)` (or `cfg_user(params, slot_params, present)`) and the golden function,
and optionally `workload(point, params)` returning a `units.OperatorCall` (or a dict of
its fields: `operands`, `cfg`, `useful_bytes`, `elems`, `workload`) for stimuli a random
draw cannot make (structured frames, captured tensors). Its parameters are the
descriptor's `PARAMS` if it has them, else the study's `model/config.py` (with `derive`);
`PER_CALL` there names the ones a call carries at run time, every other one is fixed by
the build (rendered into the study header for a simulation at another value, checked on
the card against the bitstream).

**Runtime** (`agentsparse.runtime`). `runtime.open(backend, unit, params=..., slot=...,
**options)` opens a session once per process; `params` names only the unit's accepted
parameters, and `runtime.unit_info(unit)` returns its signature, parameters and golden
path. Backends: `golden` (the unit's golden function), `sim` (the unit's RTL in the
operator kernel under Verilator against the HBM memory model on the selected preset, one
simulation per call; `sample_frames=N` simulates N frames and takes the others from the
golden model, every simulated frame compared exactly) and `card` (the bitstream on the
site card; needs `XILINX_XRT`). The card backend is for bit-exact function at model scale
and real-traffic counters: its wall-clock (host, PCIe and kernel of one call) is never a
speed-up claim, and its records say so.

- **Card tensors.** `sess.to(array, name=..., layout=..., channel=...)` places an integer
  array in card memory (layout `row`, `column`, or an operand name of the unit: that
  operand's layout) and returns a `CardTensor`; `sess.load(name, w)` does the same for
  resident data in the unit's first resident layout and is idempotent by name;
  `sess.empty(shape, dtype)` reserves an output. `CardTensor.cpu()` reads it back exactly;
  `free()` releases it. Host arrays passed to `call` go through pooled, reused staging
  buffers. `sess.call(*operands, out=None)` returns a host array; `out="card"` or a card
  tensor leaves the result on the card, and that tensor is a valid operand of any later
  call in any role (chaining), also for another unit's session on the same bitstream.
  `sess.last_timing` (`host_s`, `transfer_s`, `kernel_s`) and `sess.counters()` describe
  the last call.
- **Several units in one kernel** (amended 2026-11-24; **experimental, frozen**:
  `docs/ROADMAP.md`). `runtime.open_kernel(
  backend, units, params={unit: {...}})` opens one kernel holding `op_passthrough` and
  `units` (each as `runtime.open` names one: `"<study dir>::<unit>"` for a study's; units
  of different studies may sit side by side) and returns a `runtime.Kernel`: a `Session`
  per unit (`k["kvw"]`, `k.call("kvw", ...)`), one memory, so a card tensor made through
  any of them is every unit's operand and what one unit writes the next call of another
  reads. `sim`/`fastsim` simulate the same kernel for every call, compiled once from every
  unit's RTL at its session's parameters with one include directory
  (`harness/operator/headers.py`: a header two studies' RTL both include in different
  contents is refused); `card` needs every unit in the bitstream's `build.json`. Not
  built: engine arrays in such a kernel. `CardTensor.view(shape)` is the same memory under
  another shape (one image as `[beats, 32]` for one unit and `[bytes]` for another; no
  copy; refused where beat padding would make the bytes differ). A study's `model/`
  modules (`config`, reference wrappers) are imported as that study's also when another
  study's of the same names are loaded (`units.study_modules`).
- **Placement.** By default host streams are staged on HBM[0], host outputs on HBM[2],
  resident tensors round-robin on HBM[4..7] (operands of one call on different channels),
  and `empty()` outputs on HBM[1] / HBM[3].
- **The card lock.** A card session takes the workspace card lock itself for its whole
  lifetime, so a card run is not wrapped in `flock` of the same file (it would wait on
  itself); when another process holds it the session waits up to `lock_timeout_s` and
  names the holder. `ASP_CARD_LOCK_HELD=1` says a parent already holds it.

**Study keys** (`[harness]` with `name = "operator"`): `unit`, `baseline` (default
`op_passthrough`), `sources`, and per unit `[harness.operator.<unit>] descriptor`. A
study with several units lists them in `[study] units` (study.md). `asp harness
init|sim` and `asp deploy build|run` dispatch on it. `asp harness init [UNIT]` gives a new
study the starter unit in place of the template's worked example; for a unit whose RTL
exists it only sets the keys and adds the unit to `[study] units` (adoption). `asp harness
sim` runs at one of two levels:

- **kernel** (default): a points file (`--points`, else `harness_points.json` at the study
  root) lists calls (`unit`, `params`, `frames`, `seed`, `omit`, `with_baseline`,
  `baseline_params`), each run through the whole shell by the runtime's `sim` backend
  (and by `asp deploy run` on the card);
- **unit** (`--level unit [--unit U ...] [--set K=V ...] [--no-baseline]`): each unit's own
  top testbench `tb/<unit>/test_<unit>.py` at the point, in the unit environment against
  `OperandMemory`; what it passes to `report_traffic` is the record. A testbench that
  reports no traffic, or reports it from a `FixedMemory`, is refused (no card model). The
  baseline (above) is the `[baseline]` point of the same testbench or the `[harness]
  baseline` unit's testbench at the candidate's point.

Records: link `behaviour`, tier `sim_rtl` (with `params.memory`; unit level: the full
study point) or `fpga` (with `time_us` and `wall_*`), `ok` = bit-exact against the golden
model (unit level: every test of the testbench passed).

*Amended 2026-11-23 (the operator-harness additions of 2026-11-22 and 2026-11-23, which this
section did not yet state):*

- **The frame starter.** `asp harness init UNIT --harness operator --starter frame` writes a
  working frame unit in place of the pass-through copy (`harness/operator/starter.py`,
  `starter_frame/`): per input frame a descriptor beat and `G_MAX` query vectors, the key
  pages the descriptor lists read from a resident key image (operand 1), one output beat of
  per-query sums; `cfg_user` bit 0 (`DENSE`) reads every page, the dense baseline
  (`[baseline] params = {DENSE = 1}`). Four modules on the library's `asp_mac_lanes`,
  `asp_adder_tree`, `asp_burst_cut` and `spill_register` (whose reset the unit makes with
  `asp_rst_bridge`), each with golden function, testbench, property file and walkthrough
  section; `model/make_capture.py` and two captures under `captures/`.
- **Capture points.** A point of `harness_points.json` may name an operator-frame capture
  (`{"unit": U, "capture": "<stem>"}`): its frames are the call's input, its resident
  operands the call's, its `expected` rows the check beside the golden model. The format,
  reader and writer are `docs/operator-frames.md` (`bridge.opframes`).
- **Per-frame records.** A capture point, or a point with `"per_frame": true` (fastsim),
  records one row per frame beside the call's (params `frame` and the capture's
  `frame_<identity>` keys; the same link, tier and pairing with the baseline).
- **The `harness` regress step.** For a study with `[harness] name = "operator"` and a
  `harness_points.json`, `asp regress` runs a `harness` step after `prove`: every point and
  its baseline through the whole operator kernel on the `fastsim` backend against the
  calibrated HBM model, the C++ protocol rules on and the unit's property files bound;
  `--through harness` stops after it (`harness/operator/regress.py`).
- **Soft reset.** A kernel built with `asp deploy build --soft-reset` holds `op_soft_reset`
  between the unit select and the shell (recorded as `"soft_reset": true` in
  `build.json`; absent otherwise): a host write of 1 to `SOFT_RESET` (0x018) aborts the
  call, holds the unit in reset, fills the call's missing output frames with one zero beat
  each, and ends the call with done; `sess.soft_reset()` on the card backend. The unit's
  `rst_n` is then that module's register (lint S15). Coded, not yet run on the card.
- **Partial writes.** `CardTensor.write(array, at=k)` writes rows (`row` layout), elements
  (1-D) or columns (`column` layout) from `k` in place and moves exactly those bytes to the
  card (a sub-range sync, never rounded to pages). Coded, not yet run on the card.
- **Cell reset (all shells).** Beside `rst_n`, a unit may declare an input `rst_ni` in a
  header group noted `registered` (`cell reset [level]: rst_ni (registered, active low)`):
  the memory-path, operator and stream shells then connect it to a flop output equal to the
  unit's `rst_n` (the reset synchronizer's output, or `op_soft_reset`'s register), for the
  asynchronous reset pins of vendored cells (`harness/reset.py`, `docs/library.md`). A unit
  without the port is instantiated as before; a unit may instead bridge its own `rst_n`
  with `asp_rst_bridge` (one cycle later; the shells' streams are idle on the first two
  edges after reset, which the operator kernel simulation checks).

## mem-ctrl

A unit **inside** a memory controller, which the site card cannot offer (its controller is
hard IP). The harness is a model controller of ours for one DRAM channel, in RTL to the
hardware-style contract, simulated against a Python DRAM device model whose timing checker
fails the run on any violated constraint. It is labelled a model controller in every
record's note; it does not model the vendor controller.

- **User side:** the memory-path request/response interface (`req_*`, `rsp_*`, widths of
  the memory-path parameter header), so a memory-path unit runs unchanged in front of it
  (`rtl/mc_sim_top.sv`). One beat is one DRAM transaction (`BEAT_W = 8 x tx_bytes` of the
  timing set). Responses return in arrival order across all tags (stricter than per tag).
- **DRAM side:** one row command (ACT, PRE, PREA, REF) and one column command (RD) per
  cycle (one command in all on a single-bus standard), read data `CL + BL` cycles after
  its RD, no back-pressure. Clock: the DRAM command clock (1:1).
- **Pipelined scheduler:** stage P picks next cycle's RD and row command on registered
  state and the timers' next-cycle predictions; stage I checks the picks against the
  state of the cycle they issue in and issues them. Decision latency 1 cycle (FR-FCFS),
  2 (FCFS). A pick is never illegal at issue (`sched_drops` is counted and must be 0) and
  the oldest request's wait is bounded (`model/sched.py::oldest_wait_bound`, independent
  of the queue depth); both are asserted under random traffic for every timing set.
- **Window and return buffer:** the scheduler sees `QUEUE_DEPTH` requests; returned data
  wait in a separate return buffer of `RETURN_DEPTH` beats (>= `QUEUE_DEPTH`; 0 means
  equal), in arrival order.
- **Slots**, each a documented interface with a pass-through baseline:
  - *request slot* (`mc_req_pass`): sees each transaction (address, tag, last) between the
    front end and the queue, and the queue occupancy. **May** stall, change the address
    fetched, or mark a transaction `reuse` (not fetched; the return path repeats the beat
    returned just before it). **May not** drop, add or reorder transactions (beat counts
    and order are function; reordering for the DRAM is the scheduler's job).
  - *read slot* (`mc_rd_pass`): sees each DRAM read beat with its return slot (`RA_W`
    bits), in RD issue order (not arrival order), and `slot_cfg`. **Must** take one beat
    per cycle and keep the slot with it, with a fixed latency (every cycle adds to every
    read's latency; published controller-side codecs spend 1-12). **May not**
    back-pressure, drop or reorder beats.
  A study's unit replaces one slot module (`RD_SLOT`, `REQ_SLOT` parameters); the
  reference units are `mc_rd_mask` and `mc_req_dedup`; the default `[harness] baseline` is
  `mc_rd_pass`.
- **Parameters** (`model/config.py`, macros `MC_*`): `TIMING` (a timing set under
  `timing/`, each value cited; `hbm2_u280` is the site card's, the others are provisional,
  both ends of a disagreement ship as two sets), `ADDR_MAP` (`u280`, `rbc`), `SCHED`
  (`frfcfs`, `fcfs`), `QUEUE_DEPTH`, `RETURN_DEPTH`, `REFRESH`, `MAX_BURST`, `TAG_W`,
  `RD_SLOT`, `REQ_SLOT`, `UNIT`; simulation only, the port model in front
  (`rtl/mc_port.sv`): `PORT_LIMIT` (requests outstanding at most; the card: 17) and
  `PORT_DELAY` (cycles added to every response beat; the card's platform: about 165 ns).
- **Counters** (in the harness, never in the controller or a unit: `mc_counters` in the
  simulation tops observes `mc_top`'s event port `cmd_ev`): row hits, misses, conflicts
  (by each request's first command), commands by type, queue occupancy sum and maximum,
  refresh blocking, user-port stalls and beats, picks dropped at issue, row picks that
  yielded; the simulation adds the read latency distribution. **Coefficients:**
  `port_efficiency`, `gbps`, `peak_fraction` (against the device peak), row-outcome
  rates, `occ_mean`, `ref_busy_fraction`, latency mean / p50 / p95 / max, and with
  `port = "u280"` (the consumer takes a beat every third cycle: the card's 300 MHz port at
  a 900 MHz memory clock) `port_efficiency_card`, read like the card's.
- **Records:** tier `sim_rtl`, link `behaviour`, harness `mem-ctrl`; a slot unit and the
  slot's pass-through (`role: baseline`) at the same params; cost at `synth_fpga`,
  `synth_asic` and `route_asic` of `mc_top` (without the harness's counters) with the
  pass-through (`baseline`) and with the unit (`candidate`), same params. Records of the
  pipelined controller's behaviour carry the variant `pipelined`.
- **CLI:** `asp harness init` (a read-slot unit, its golden model and testbench) and
  `asp harness sim` (the unit and the pass-through behind memory-path units) in a study
  with `[harness] name = "mem-ctrl"`.
- **Claim:** trends against the card records, not absolute agreement (README,
  *Validation*). A Ramulator co-simulation backend is deferred.

## Conventions

- **Harness parameters in a study (lint S2).** A harness exposes its parameter names to
  lint through `agentsparse.harness.parameter_macros(name)` (`{header macro: name}`, built
  from the harness's own `model/config.py`). A study with `[harness] name` set may list
  those names (or their macros) in a module's `Parameters:` tag, and their macros count as
  used parameters. Registered: `memory-path` (`MP_*`), `replay` (`RP_*`), `stream`
  (`ST_*`), `operator` (`MP_*` and `OP_*`), `mem-ctrl` (`MC_*`); a new harness adds one
  entry to the registry in `agentsparse/harness/__init__.py`.
- **Timing verdict, one rule** (`agentsparse.hwtools.vivado.timing_verdict`). A Vivado
  stage is `met` (WNS >= 0), `failed` (WNS < 0, a report that did not parse, or no timed
  path although the design holds registers: a misnamed clock port), or `n/a`: Vivado timed
  no path and the design holds no FF, BRAM or URAM, so it has no register-to-register path
  and no timing verdict. `n/a` passes the regress synthesis step (`asp regress` prints
  `timing n/a`), its records are `ok: true` and their note says why and points here: to
  time a combinational module, measure it between an input and an output register in an
  out-of-context wrapper, as the replay harness does for a cell (*Cell-alone cost*
  above). The clock search refuses an `n/a` design (fmax is undefined). A stage is also
  `failed` when a register clock pin is reached by no constrained clock, or when more than
  one clock is defined (`clock_coverage`): Vivado's `check_timing` (`no_clock`) decides when
  it was read, `hwtools/tcl/asp_clocks.tcl`'s clock facts name the pins and decide only
  without it, and more than one defined clock fails on the facts. The flow writes one
  `create_clock` and nothing between clocks, so a second domain would be untimed; the note
  names the clocks or endpoints, and says so when the two readings disagree, the facts are
  incomplete, or there is no reading (then the old WNS rule stands). A
  design with two clocks is refused until multi-clock constraints exist (decided 2026-11-24). The yosys estimate (`est_fpga`) reports no timing, so it has no such check.
- **Tool jobs under a host-wide limit** (`agentsparse.hwtools.slots`). Vivado, Vitis HLS
  and v++ take a slot of the `vendor` pool (`ASP_VENDOR_JOBS`, else site key
  `vendor_jobs`, else 3); yosys + OpenSTA (ASAP7) and OpenROAD post-route runs take a slot
  of the `asic` pool (`ASP_ASIC_JOBS`, else `asic_jobs`, else 2). A harness step that runs
  tool jobs in parallel sizes its worker pools from those limits (`slots.workers`), never
  from literals.

## History

This version and the ones before it, newest first: 1.4 (2026-11-27: the operator testbench's report fold, a metric whose calls
disagree is refused, adopted from the proposals of 2026-11-27. 1.3,
2026-11-26: stream, when a baseline comparison is like for like).
