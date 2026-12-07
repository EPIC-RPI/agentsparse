# replay harness

Function and cost of an arithmetic cell on real data, without a streaming system
(docs/contracts/harness.md, section "replay"). A study supplies a cell; the harness runs it
through a fixed multiply-accumulate core fed by captured vectors and reports it next to the
exact cell in the same core.

## The cell contract (`agentsparse/harness/cells/`)

A cell is three files that must agree, checked by `cells.check()` (the drift check):

| File | Holds |
|---|---|
| `<name>.sv` | the module: combinational `a, b -> y`, or pipelined `clk, rst_n, in_valid, a, b -> out_valid, y` with `localparam int LATENCY`; `parameter int W` and `localparam int OUT_W` in the parameter list |
| `<name>.toml` | sidecar: `name`, `op` (`mul`, `add`), `class` (`exact`, `approximate`), `signed`, `widths = {a, b, y}`, `latency`, `twin`, `description`, `source`, `references`, optional `[params]` (cell parameters) and `params_from` |
| twin | `numerical(a, b, **params)`: vectorized NumPy, signed int64 in and out, bit-accurate; named in the sidecar as `module:function`, imported with the study's `model/` and the sidecar's directory on the path (the older `file.py:function` still loads) |

Library cells (`rtl/`, twins in `model/`):

| Cell | What | Source |
|---|---|---|
| `mul_exact` | exact signed 8x8, the baseline | textbook |
| `mul_exact_p2` | exact, pipelined form (2 cycles); tests the pipelined contract | textbook |
| `mul_trunc6` | Baugh-Wooley array without the partial-product bits of the 6 low columns | Baugh and Wooley 1973; truncation family of Schulte and Swartzlander 1993, without correction |
| `mul_udm` | sign-magnitude over Kulkarni's under-designed 2x2 block (3x3 = 7) | Kulkarni, Gupta, Ercegovac, VLSI Design 2011 |
| `add_exact` | exact signed 8-bit adder, growth bit | textbook |
| `add_loa4` | lower-part-OR adder, 4 OR-ed bits | Mahdiani et al., TCAS-I 2010 |

A study's own cell: put the three files anywhere (`asp harness init` writes a starter in
`hw/rtl/`, its twin in `model/`) and pass the sidecar path wherever a cell name is accepted
(`cells.load("path/to/cell.toml")`, `asp replay run --cell path/...`), or name it once in
`study.toml` (`[harness] cell = "hw/rtl/my_cell.toml"`).

**Cell parameters.** A sidecar `[params]` entry that is also a module `parameter int` is a
settable cell parameter (`docs/contracts/harness.md`, *Replay harness*). One parameterised cell replaces a family of
generated copies:

```toml
# hw/rtl/mul_or_sm.toml beside hw/rtl/mul_or_sm.sv (parameter int K = `K, C = `C_SM)
twin = "or_cell:sm"            # model/or_cell.py: def sm(a, b, K=4, C=3)
params_from = { C = "C_SM" }   # C is the study's derived C_SM
[params]
K = 4
C = 3
```

`asp replay run --set K=6` takes K = 6 (and C from `derive()`), `asp replay run --grid
K=0,2,4,6,8` runs every point with the baseline once; the value reaches the module
(`#(.K(6))`), the twin (`sm(a, b, K=6, C=33)`) and the `params` of every record.
`cells.load(sidecar, {"K": 6})` / `cell.bind(params)` in Python. `asp sweep --grid
K=0,2,4,6,8` regresses the cell's own testbench at each point (the module takes the
point's values from the study's `params.svh`, the starter's testbench gives the twin the
same `config.PARAMS`).

Evidence per cell:

- `cells.characterize(cell)`: exhaustive over every input pair up to 8x8 (65,536), uniform
  samples above; `error_rate`, `med`, `nmed`, `mred` (over pairs with a non-zero exact
  result), `wce`, `bias`, `mag_bias` (mean |y| - |exact|: negative for a cell that shrinks
  magnitudes, whose `bias` can still be 0) and `mag_bias_rel`. `asp replay cells --errors`
  (or `--markdown`, `--records FILE`) prints the library catalogue (`cells/README.md`).
- `cells.rtl_check(cell, build_dir)`: the RTL in Verilator on every input pair against the
  twin, so the twin is shown bit-accurate rather than assumed (testbench `tb/cell/`).
- `asp replay characterize CELL --capture C [--set K=6 --set ACC_W=20]` (`run.capture_check`),
  before a model-scale `asp replay eval`: the cell on whole captured rows (every feature,
  cut to a multiple of `LANES`, every weight row and every activation row; `--rows N` checks
  the first N and the verdict line says so) against the baseline cell. **Fails** (exit code
  1) when a vector's accumulation in the core's order saturates at `ACC_W` (with the bits
  the exact partial sums need, over the rows checked) or the exact golden core disagrees
  with the capture's `output_int`: defects of the set-up. **Warns** (exit code 0) on drift
  (`|dot_bias_rel|`, the signed bias) and gain (`|dot_gain_rel|`, the gain of the error on
  the exact result with both means removed: a sign-magnitude cell that shrinks magnitudes
  has zero signed bias but a negative gain) beyond 0.01: they describe the cell, and `asp
  replay eval` measures what they cost; `--strict` or an explicit `--tol` makes them fail.
  Inside a study the cell takes the study's parameters (`config.PARAMS`, `--set` on top) and
  the output names them; a cell failing the drift check exits 2. It writes no record
  (`asp replay run` records `dot_gain_rel`).

## The core (`rtl/`)

```
host load port ──► act RAM (1 row, C words) ──┐
                   wt RAM (M rows x C words) ──┼─► replay_datapath: replay_lanes (LANES cells) ─► replay_reduce ─► result RAM ─► host read port
replay_ctrl: addresses + tags ─────────────────┘                     operand reg, cell, product reg     adder tree reg, accumulator
```

One job is one activation row (`cfg_chunks` chunks of `LANES` elements) against
`cfg_rows` weight rows: one chunk per cycle, the chunk's `LANES` products summed exactly,
the chunk sums accumulated in order in `ACC_W` bits, results in the result RAM when `done`
pulses. At the default `ACC_W` (32, at least `ACC_EXACT_W = SUM_W + ACT_AW`, 26) no add can
overflow and the accumulator is a plain adder; a narrower `ACC_W` (`--set ACC_W=20`, a core
parameter: `config.CORE_SETTABLE`) builds an accumulator whose every add saturates, and the
golden model (`model/replay.py::accumulate`) saturates at the same add in the same order. Cycles per job:
`cfg_rows * cfg_chunks + PIPE_FIXED + LATENCY + 1` (`model/replay.py::job_cycles`; the
simulation checks it on every job).

| Module | Golden function | Testbench |
|---|---|---|
| `replay_ctrl` | `model/replay.py::schedule` | `tb/replay_ctrl/` |
| `replay_lanes` | `model/replay.py::lane_products` | `tb/replay_lanes/` |
| `replay_reduce` | `model/replay.py::reduce_chunks` | `tb/replay_reduce/` |
| `asp_ram_sdp` (harness library) | `harness/lib/model/asp_ram_sdp.py::ram_trace` | `harness/lib/tb/asp_ram_sdp/` |
| `replay_core` | `model/replay.py::replay_job` | `tb/replay_core/` (captured vectors) |
| `replay_datapath` | none (structural: lanes then reduce; instantiated by the core, costed alone as scope `datapath`) | via its submodules and the core |
| `gen/replay_cell.sv` | none (structural, generated) | via the core |

Parameters live in `model/config.py` (`PARAMS`); `rtl/gen/` holds the generated defaults
(`replay_params.svh` with `RP_*` macros, `replay_cell.sv` with `mul_exact` in the slot).
A run writes its own `gen/` into the build directory for its cell and overrides.

The host side is `sim/env.py` (load RAMs, start, count cycles, read results). There is no
`fpga/` or `host/` yet: the core is costed out of context, not deployed.

## Entry point

```python
from agentsparse.harness.replay.run import run
out = run(["mul_trunc6", "hw/rtl/mul_or_sm.toml"], "captures/layer10.capture.json",
          build_dir="/abs/build/replay", study_dir=".", through="impl",
          points=[{"K": 4, "C_SM": 0}, {"K": 6, "C_SM": 0}])
```

or `asp replay run --cell mul_trunc6 hw/rtl/mul_or_sm.toml --grid K=4,6 --set CORR=0
--through impl` (in a study, `--cell` and `--capture` default to `[harness] cell` and
`capture`). Steps, in order (each records; absent tools are skipped). The steps are
cumulative: `--through asic` also runs Vivado synthesis **and place and route** before the
ASAP7 pre-layout step, and `asic-route` adds OpenROAD on top. `--only STEP` runs one cost
step alone, without the function steps or the other cost steps: `--only asic` is the ASAP7
pre-layout step and nothing else (no Vivado), `--only asic-route` OpenROAD alone, `--only
impl` one Vivado run (it writes the synthesis and the routed records). `--no-asic` drops
both ASAP7 steps.
`--asic-corner tt|ss|ff` (default `tt`, `asic.platform.DEFAULT_CORNER`) is the corner of
both ASAP7 steps.

| Step (`--through`) | Record (`link` / `tier`) | `params.SCOPE` |
|---|---|---|
| drift check | refuses to run on drift | |
| characterisation (`model`) | `function` / `model` | `cell` |
| dot-product error on the capture vs the exact cell, predicted cycles (`model`) | `function` / `model` | `core` |
| twin vs RTL, every pair (`sim`) | `function` / `sim_rtl` | `cell` |
| core on the capture, bit-exact and cycles (`sim`) | `function` / `sim_rtl` | `core` |
| Vivado out of context at `clk_mhz` (`synth`) | `cost` / `synth_fpga` | `cell`, `datapath`, `core` |
| the same run placed and routed (`impl`) | `cost` / `route_fpga` | `cell`, `datapath`, `core` |
| yosys + OpenSTA, ASAP7 TT, pre-layout (`asic`) | `cost` / `synth_asic` | `cell`, `datapath`, `core` |
| OpenROAD post-route, ASAP7 TT (`asic-route`, `agentsparse.asic.route`) | `cost` / `route_asic` | `cell`, `datapath`, `core` |

`--scope cell --scope datapath` restricts the cost scopes. `datapath` is
`rtl/replay_datapath.sv`: the lanes and the reduction, no RAMs and no control; in the core
the RAMs (flops at the ASIC sizes) dominate the area, so the datapath is the scope where a
cell's saving shows. Every record carries the cell's parameters at its point next to the
scope keys. The exact cell of the same operation (or `[harness] baseline`) runs once with
the same scope `params` (`role: baseline`) and is recorded once per candidate point, so
`results.vs_baseline` pairs every point. `asp replay table <records>` prints one row per
cell and point (`report.py`). Vivado runs take a host-wide vendor slot
(`agentsparse.hwtools.slots`), so the pool here and other agents share the limit.

**What a cost record says about itself.** Every record carries the cell's parameters:
the settable ones at their values and the fixed constants of the sidecar's `[params]`
(`mul_trunc6` records `T = 6`; `run.recorded_point`). A Vivado record is `ok: false` when
the run failed or its timing was missed, by the rule `flow/regress` applies
(`hwtools.vivado.timing_verdict`; a routed stage must also route completely; the post-route
power record follows its run), and its note says `TIMING MISSED` with the WNS. A
`synth_asic` record is `estimated: true`, `ok: false` on a negative setup slack, and names
its libraries: `hwtools.synth.asap7_sta` maps the netlist, takes its area and times it at
one corner (`--asic-corner`, default TT), from the per-category RVT liberties of that
corner that `agentsparse.asic` reads (with the same liberty-area corrections; the TT INVBUF
file has wrong areas, `asic.platform.corrected_libs`), merged for yosys and ABC the way
ORFS merges them (its dont-use cells marked) into `<build>/asap7_lib/`. `params.corner` is
that corner, `tools.liberty` names the merge and its files, and the note gives the corner's
voltage and temperature from the library header. Records written before 2026-11-21
mapped with the site's `asap7_merged_lib` (on the reference host ORFS's `gcd` FF merge,
0.77 V, 0 C) and timed at TT; they say so in their note and carry `corner: ff`.

Accuracy: `asp replay eval --cell ... --grid K=4,6 --layers 10 -m <model> --include
'*mlp.down_proj'` (`accuracy.evaluate`) writes one shared specification per cell and point
(`arithmetic.cell` = the twin's `module:function`, `arithmetic.params` = the point), runs
the injector (`tmi` from `ASP_TMI`, the site key `tmi`, beside the injector's Python, on
`PATH`, or in a `tmi` environment beside the running one: `accuracy.tmi_command`) with the twin's directories and this package on `PYTHONPATH`, the cell only on the
`--layers` targets (`--layer-glob`, default `*layers.{L}.*`), and records each result as
`accuracy` / `eval` with `params` `{SCOPE: model, LAYERS, <cell point>}`. The exact cell runs
once (the exact design on every target) and is recorded as the baseline of every point.
`accuracy.record_eval()` imports a document written by hand. **What the numbers rest on:**
a candidate's products come from its own twin (or, for a cell labelled `exact` and proven
exact by `cells.exactness`, from the injector's exact path; the label alone never takes
it), and the twin must be the RTL: `asp replay eval` looks for a passing twin-against-RTL
record (`function` / `sim_rtl`) made on the cell's current sources and point
(`tools.cell_digest`), runs that check first when there is none, and refuses the cell when
the newest one failed. The record says which arithmetic ran (`tools.products`) and cites
the check (`record:<id>` in `artifacts`, its id in the note). Staleness does not follow
that citation: an accuracy record consumes the cell's sidecar and twin, not its RTL, so an
RTL change leaves the record fresh while its check goes stale; the next `asp replay eval`
checks again. Without `--layers` the cell is
on every included target (the injector's table path makes that about a minute for an 8x8
cell). `--cell-mode`, `--check-rows` and `--stream-stats` go to the injector; with
`--stream-stats` the record cites `<label>.stream.json` and carries `acc_bits`,
`acc_abs_sum_bits` (`docs/contracts/results.md`, *Conventions*). For synthesized stateless
cells, `asp replay emu <cell.toml>` checks equivalence between the Yosys gate netlist, the
Python twin, and the RTL and runs bit-sliced GPU netlist emulation (`docs/emulation.md`).

The core in the forward pass: `asp replay eval --unit
agentsparse.harness.replay.model.replay:matvec --grid ACC_W=32,19 -m <model> --include
'*mlp.down_proj'` runs the core's golden model (`matvec`, with its checked torch fast path
`matvec_torch`) as the injector's `unit_model` on every vector, the cell from `--cell` (or
`[harness] cell`, else `mul_exact`) passed as `CELL` with its parameters; the injector's
exact path is the baseline (`docs/contracts/bridge.md`, *Unit golden model*). `ACC_W` on the cell path
is refused: there the injector accumulates exactly.

## Captures

The bridge format (`<name>.npz` + `<name>.capture.json`). `capture.quantize` uses the
injector's own integers (`input_int`, `weight_int`) when the capture carries them and no
spec is given; otherwise it quantizes symmetric int8 by the spec's `quant` (default: input
per tensor, weight per row). `capture.cut` keeps the first rows, features and weight rows
that fit the RAMs. `capture.write_synthetic` makes a test capture (Student-t activations).

## Known limits

- The core takes multiplier cells only (`op = "mul"`, 8x8 -> 16); adder cells are
  characterised and costed alone. A MAC whose accumulation adder is the swappable cell is
  not built.
- The ASAP7 core is costed with small RAMs (`ACT_AW=4, WT_AW=6, RES_AW=4`) because the
  pre-layout flow maps RAM arrays to flops; its area is dominated by those flops.
- Cell-alone costs put the cell between input and output registers (a bare combinational
  cell has no timed path out of context); the registers are in the LUT/FF/area numbers.
- Out-of-context Vivado numbers are optimistic against a full design; ASAP7 numbers have
  zero wire load: relative comparisons only.
- The pre-layout ASAP7 step (`synth_asic`) maps with the site's merged liberty, whatever
  its corner, and times at TT; a `synth_asic` area is therefore not the corner of the
  routed (`route_asic`, TT) area beside it unless the merged library is a TT one.
