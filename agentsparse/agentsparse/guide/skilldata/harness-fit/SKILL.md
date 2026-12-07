---
name: harness-fit
description: Choose the harness that stands in for the brief's landing spot (memory-path, stream, operator, mem-ctrl, replay, or none), set it up before writing RTL, and write down where the real landing spot differs. Use while writing the contract's Interface section, or when `asp next` says a behaviour question needs a harness.
---

# Fitting the unit to a harness

A harness is a stand-in for a landing spot the group cannot build: it supplies traffic,
memory and a consumer, a **baseline unit** in the same place, and counters (contract
`harness.md`). Its numbers are *transferable coefficients* (port efficiency, cycles per
element, requests), not the landing spot's speed. Saying that plainly is half the job.

## Choose

Answer in order; the first *yes* is the harness (the package's `docs/harnesses.md` has the
same decision with each harness's ports and traps):

1. An arithmetic cell (multiplier, adder) to judge on real data: `replay`.
2. A unit inside the DRAM controller (sees transactions before the scheduler, or read beats
   as they return): `mem-ctrl`.
3. A unit that issues memory reads: called from a model's forward pass with a per-call
   input stream and resident operands, `operator`; otherwise `memory-path`.
4. A stage between a producer and a consumer (codec, quantizer, filter): `stream`.
5. Judged on its own, function and cost only: `none`.

| Harness | Baseline | You get |
|---|---|---|
| `memory-path` | `mp_passthrough` (or your `baseline_job`) | `port_efficiency`, `gbps`, `requests`, `beats_per_request`, `cycles`, bit-exact output; simulation, then the card |
| `stream` | `st_passthrough` | `in_beats_per_cycle`, `out_beats_per_cycle`, `latency_cycles`, `cycles`, stall counts; simulation, then the card |
| `operator` | `op_passthrough`, or a dense mode of your unit (`baseline_params` in a point) | `cycles` per call, `res_requests`, `res_beats_delivered`; `golden`, `sim` and `card` backends of one operator |
| `mem-ctrl` | `mc_rd_pass` (read slot) / `mc_req_pass` (request slot) | `lat_mean`, `lat_p95`, `row_hit_rate`, `row_conflict_rate`, `peak_fraction`, `port_efficiency_card`; simulation and cost only, no card |
| `replay` | `mul_exact` (exact cell) | function on a capture, cost at cell / datapath / core scope, accuracy through the injector |
| `none` | a point of the same unit (`study.toml [baseline] params`) | function and cost; no behaviour link |

If the brief asks about behaviour against a baseline, `none` cannot answer it.

## Set up, before any RTL

The harness fixes the unit's port names, widths (its generated header) and job builder, so
give the study its starter before writing the unit:

```bash
asp harness init --harness NAME [UNIT]   # sets [harness] in study.toml; the unit name is positional
asp regress --through sim_rtl
asp harness sim             # memory-path, stream, operator, mem-ctrl: unit and baseline
asp replay run --through sim   # replay: cell and exact cell on the capture
```

The `replay`, `operator`, `stream` and `memory-path` starters remove the template's
worked example, property files included, and set `[study] top` to the new unit or cell:
only while `[study] top` is `sparsify_unit`; a changed module is kept with its bench; nothing is removed outside git. After the `mem-ctrl` starter remove it yourself (`asp next` prints
the `git rm` command) and set `[study] top` to your unit. The
example's header to copy stays in the first commit:
`git show $(git rev-list --max-parents=0 HEAD):hw/rtl/keep_filter.sv`.

`asp harness describe <name>` prints a harness's ports, parameters (and how a study sets
them), width rules and baseline: read it before the contract's Interface section, since the
starter (`asp harness init`) comes after the contract. The README paths below are in the
package.

- **memory-path** (`agentsparse/harness/memory_path/README.md` in the package): the unit
  speaks `start/done`, `cfg_*`, `req_*` (byte address, beats, tag), `rsp_*`, `out_*`, with
  every width from `mp_params.svh`. `asp harness init [UNIT]` writes `model/<UNIT>.py`
  with `run` and `job`; edit those first, then the RTL, then `harness_points.json`. If the
  golden model lives in another file, every point in `harness_points.json` names its job
  builder: `"job_ref": "model/<file>.py::job"`. `asp regress --set`, `asp sweep` and
  `asp harness sim --set NAME=V` all build the unit at an overridden point of the study's
  parameters. Requests must
  not cross a 4 KiB page. Requests are what the memory prices, not bytes: short requests
  are slow however few bytes they read. A simulation shorter than about 20 round trips
  measures the ramp, and its records say so. Measure speed in `sink` mode (`drain` shares
  the port with the write-back).
  - **A unit whose output is wider than what it reads** (it expands, decompresses or merges
    streams) is capped at 1/N of the port by the default one-beat consumer: declare a wider
    consumer, `--set OUT_BEATS=2` (or 4), so that cap is not mistaken for the unit's
    speed. Records of a wide consumer carry `OUT_BEATS` in their params; on the card it is
    its own bitstream (`asp deploy build --set OUT_BEATS=2`).
  - **A unit that changes the volume** (expands, compresses) states its baseline:
    `[harness] baseline_job = "model/<file>.py::<function>"` returning the pass-through job
    that delivers the same information.
  - The harness baseline has no cost record of its own (`asp synth` costs only the study's
    top): quote the unit's cost as its own, not as a difference, unless a point of your
    own unit is a fair cost baseline.
- **stream** (`agentsparse/harness/stream/README.md`): framed `in_*` and `out_*` streams and
  `cfg_user`; `IN_W` and `OUT_W` are multiples of 8 (8 to 1024), one dividing the other,
  set in `model/config.py` or with `--set`. A job is one frame and must produce at least
  one output word. Source modes `full`, `pattern`, `random`; consumer modes `sink`,
  `throttled`, `check`.
- **operator** (`agentsparse/harness/operator/README.md`): the memory-path ports plus
  `cfg_frames`, the operand table and an input stream; `IN_W = OUT_W = 256` (pack your
  elements into beats). `model/<unit>.py` ships `SIGNATURE`, `cfg_user(params)` (or a
  `CSR` field map) and the golden function; parameters live in `model/config.py`
  (`PER_CALL` names the ones a call carries). A unit reading two operands that may sit on
  different channels uses one tag per operand or completes one before the other.
  - **A unit that works frame by frame** (one decode step of one KV head, `G` queries
    sharing one selection, pages read from a resident image, many frames per call):
    `asp harness init UNIT --starter frame` writes a working unit of that shape
    (descriptor beat, `G <= 4` queries of 128 int8, resident pages, a dense mode as its
    baseline) with tests, property files, two operator-frame captures and
    `harness_points.json`; `asp regress --through harness` then runs it through the
    whole kernel on fastsim with a record per call and per frame. Replace its arithmetic,
    keep the frame plumbing.
  - **Real frames**: write them as an operator-frame capture (`docs/operator-frames.md`,
    `agentsparse.bridge.opframes.write`), check them with `asp bridge frames check`, and
    name them in a point: `{"unit": U, "capture": "captures/<stem>", "with_baseline":
    true}`.
  - From another process (the injector), the unit is `"<study dir>::<unit>"`.
  - **Another study's unit in the same kernel** (experimental and frozen, `docs/ROADMAP.md`;
    a writer of the image another study's unit reads): `[harness.kernel] units = ["<yours>", "<dir>::<theirs>"]` and `pins =
    { "<dir>" = "<commit or tag>" }` in your `study.toml`; `asp deploy build`, `asp fit`
    and `asp harness sim` then build that kernel from your directory.
    `runtime.open_kernel(backend, [...])` opens it with one session per unit and one
    memory (`CardTensor.view` gives one image the shape each unit's signature wants); a
    sequence of their calls judged step by step is a scenario run
    (`agentsparse.bridge.scenario`), host-driven (the call sequencer is frozen), one record.
- **mem-ctrl** (`agentsparse/harness/mem_ctrl/README.md`): the unit replaces the read slot
  (one beat per cycle, fixed latency, no back-pressure, no drop or reorder) or the request
  slot (may stall, remap or mark `reuse`; may not drop, add or reorder). It is a model
  controller of ours: claim trends against the card, not absolute latencies.
- **replay** (`agentsparse/harness/replay/README.md`): a cell is three files that must
  agree (`.sv`, sidecar `.toml`, twin `numerical(a, b, **params)` in `model/`); the core
  takes multiplier cells (8x8 to 16) only; adders are costed alone. Cell-alone cost puts
  the cell between registers, and those registers are in the numbers.
  Before `asp replay eval`, run `asp replay characterize --capture <capture>` (with the
  point's `--set`). It fails on set-up defects: an `ACC_W` that overflows a captured vector,
  a golden core that disagrees with the capture. The bias it prints (signed or magnitude,
  along whole dot products) describes the cell; the model-scale evaluation decides whether
  it matters, so evaluate the candidate anyway and quote the bias beside the result.
  The core's cells are signed 8x8 multipliers (`mul_exact` is signed): an unsigned cell
  or another width does not fit the core; study it with harness `none` and an exact
  multiplier as a point of the same unit.
- **none**: declare the baseline as a point of the same unit, for example
  `[baseline] params = {DENSE = 1}`, so `asp sweep` runs and records it beside every
  candidate point.

## Write down where the landing spot differs

In contract section 2, one or two sentences, as quantities where you can. For example
(invented numbers, the shape is what matters): "The real
controller issues 64-byte requests at up to 8 outstanding; the harness uses 32-byte beats,
16-beat bursts and 17 outstanding (one HBM pseudo-channel)." "The real MAC array is 16x16
at 1 GHz; the replay core is 8 lanes at 300 MHz." The dossier's projection step needs
exactly this, and a reader needs it to know what the numbers do not say.

## Not in reach

- **Card procedure (`asp deploy build` / `run`).** Bitstream links (~1.5–2 h) and card runs
  are human-gated: run only when authorized in `brief.md`. Every run on the Alveo U280 is
  serialized through the host's card lock file (for example `<workspace>/.card.lock`, after
  sourcing `/opt/xilinx/xrt/setup.sh`). For **`memory-path`** and **`stream`**, pass
  `asp deploy run --lock <lockfile>` (or wrap the command in `flock <lockfile>`). For
  **`operator`** (`asp deploy run`, `agentsparse.runtime` with `backend="card"`, or `tmi
  eval` on the card), the runtime session acquires the `flock` in-process for its lifetime:
  do **not** wrap it in an outer `flock` on the same file unless `ASP_CARD_LOCK_HELD=1` is
  set, or it will deadlock waiting on its parent. Only a kernel built with `asp deploy
  build --soft-reset` can recover a wedged unit without a bitstream reload (no recorded
  bitstream has it) — prove `sim_rtl` and the `harness` step first (`mem-ctrl` has no card
  path).
- **GPU evaluation (`asp replay eval`).** Human-gated on the shared GPU (`tmi` env via
  `site.json` `"tmi"` or `$ASP_TMI`).
