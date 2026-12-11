# Status and roadmap

Experimental research tooling, developed for one group's own setup (an Alveo U280,
Vivado/Vitis 2023.2, ASAP7 with OpenROAD) and offered as that and no more. This page
states what exists, what is known to be weak, and what comes next. For one table of
**core, experimental and archived** features when starting a study, see
[`archived.md`](archived.md); for how the code was made, see the README's
"How this was made and how far to trust it".

Goal: equip co-design researchers (RTL familiarity at roughly a pipelined RISC-V core) with
tools that take a hardware-inspired algorithm to readable, tested RTL and auditable
feasibility evidence anchored to a baseline. Understanding the hardware comes before any
number.

## Direction

The project takes a co-design algorithm to hardware support. It makes no claim of being
first or best, and does not argue RTL against HLS. What it should be is a useful
codebase, shown by designs carried end to end onto the FPGA with a real model.

- **Wrap tools; adopt known-good parts.** Checks run on Verilator, yosys/slang and
  SymbiYosys output rather than on home-grown parsers; library cells come from PULP
  `common_cells`/`axi` (vendored unmodified, credited in
  `agentsparse/harness/lib/third_party/THIRD_PARTY.md` and [`../NOTICE`](../NOTICE))
  before anything is written here.
- **Case studies exist to find gaps in the hardware tooling**, not to perfect the
  algorithm under study.
- **Readable means auditable.** A module should hold one job; the size ceiling is meant
  to force sub-modules, not tighter text: it counts statements (120 a module), not lines,
  beside an advisory measure of responsibility.
- **Two end-to-end designs** drove the tools: precision-scaled sparse attention as a unit
  beside a compute core (clustered KV pages with scored centroids, bit planes fetched
  sparsely), and a whole decode kernel (below). The attention study is not in this repository; the decode
  kernel is, as a frozen snapshot (`examples/decode-kernel/`); the
  shipped reference unit (`agentsparse/harness/operator/units/topk_matvec/`) and the
  tutorial are.
- **Kept:** the design browser (the way agents show hardware to people) and the HLS
  flavour (a way to explore architecture; the decode kernel's element-wise tasks use it).
- **Not on the path now:** analytical roofline/energy models, non-LLM workloads, new
  numeric formats, closed-loop design-space search.

## The decode kernel

A Llama-3.2-1B decode kernel for one Alveo U280, using HBM only, with integer linear
layers (4-bit weights) and binary32 stages in a declared order between them, was built with these tools by AI agents: a NumPy emulator that
defines every bit, RTL units (among them a linear engine and a sparse attention unit) and
element-wise tasks in HLS C++, joined as a TAPA task graph and linked with the half-SLR
floorplan of `asp floorplan`. Its bitstream runs on the card and returns the tokens of
its reference runs: every call of its evidence set (contexts from 16 to 64k tokens, dense and sparse
attention) matched its reference bit for bit on the fields that were compared (each
step's token and top two, the block inputs where probed, and the appended K/V; the
quantisers' codes were not compared on the card), with the kernel clock measured at about
295 MHz on the card (300 MHz requested). The references are runs of a GPU mirror of the emulator's arithmetic; the mirror was tied
to the NumPy emulator directly on two calls, on earlier bitstreams. Not yet independently audited: the evidence set and the scripts that compared it,
the cycle and rate figures, and the model's accuracy, which was measured on GPU emulators
of the same integer model rather than on the card; no fault cases ran on the final
bitstream. Its sources, emulator, link inputs and card evidence are in
[`examples/decode-kernel/`](../../examples/decode-kernel/README.md), a frozen snapshot with
its own limits page; the studies' histories are not published. What building it showed the framework lacks is under "Known weak spots".

## What exists

| Area | State | Where |
|---|---|---|
| Study flow (`asp new`, `next`, `lint`, `regress`, `sweep`, `synth`, `dossier`) | **Core**; used by the authors' studies and by two studies run by fresh agents from the public tree alone (an RTL approximate multiplier and a two-task HLS dataflow design) | `README.md`, [`getting-started.md`](getting-started.md), [`tutorial/`](tutorial/README.md) |
| Contracts (`results` 1.9, `study` 1.12, `hardware-style` 1.4, `harness` 1.4, `bridge` 1.0, `brief` 1.5; each file states its version) | Active and enforced; **not yet reviewed as a whole** (rules marked "pending review" in `hardware-style.md`), and hard for a person to read (weak spots below) | [`contracts/`](contracts/README.md) |
| Records: append-only, typed, retractable, clock- and preset-keyed | **Core** | [`contracts/results.md`](contracts/results.md), [`tool-results.md`](tool-results.md) |
| FPGA cost (Vivado OOC synthesis and route, hierarchical per-child counts, WNS margin warning) | **Core** | [`testbench.md`](testbench.md), `agentsparse/flow/` |
| ASAP7 7 nm cost (`asp asic`): FakeRAM macros, TT liberty area fix, `--role baseline`, hold repair, RTL/gate activity power, `asp asic explain` | Working (limits below) | [`asic.md`](asic.md) |
| Verification (`asp gls`, `asp mutate`, `asp equiv`, `asp prove` with SymbiYosys, sequential equivalence between revisions, random initial state, protocol monitors) | **Core** | [`verification.md`](verification.md), `agentsparse/harness/lib/` |
| Declared negative controls (`[[negative_control]]`: a planted fault must be caught by a check; one that nothing catches blocks `asp next`) and mutation evidence per module | **Core** | [`verification.md`](verification.md), [`contracts/results.md`](contracts/results.md) |
| Files pinned from another study (`[[depends]]`, `asp depends check\|pin`): a kernel's emulator as a unit's golden, by commit and digest | Working; whole files only | [`commands.md`](commands.md), [`contracts/study.md`](contracts/study.md) |
| Stream layouts of a kernel as checked data (`asp kernel streams check\|emit`, `asp kernel units`): one layout file generated into each unit's headers, each unit judged at its pin | Working; reading and checking only, it builds nothing | [`commands.md`](commands.md), [`contracts/study.md`](contracts/study.md) |
| Timed ports for any study (`asp synth --io-delay`, `[target] io_delay_ns`); every synthesis record says whether its ports were timed | **Core** | [`harnesses.md`](harnesses.md) |
| HLS dataflow checks: a generated task simulated at RTL level under random stalls with a deadlock watchdog (`asp harness stall`, a recorded study step with `[stall]`, a shared-producer mode with channel depth); a schedule lint of a Vitis HLS or TAPA build (`asp lint --hls-build`); co-simulation right after `sim_rtl` under a no-progress watchdog (`[cosim]`) | Working. The stall check named a real deadlock in a fresh agent's HLS study that C simulation, every record and the vendor co-simulation missed. It starts registers at zero, so it missed one reset defect a random-start bench found | [`harnesses.md`](harnesses.md), [`verification.md`](verification.md), [`examples/`](examples/README.md) |
| System check (`asp bridge system check\|measure\|audit`): a quantised model's kernel against an emulator with the kernel's arithmetic, per step and per probe, with a tolerance rule per arithmetic path, negative controls and qualified verdicts | Working in simulation, on emulator runs and on card runs of the decode kernel (some calls; the rest were compared by the kernel's own scripts) | [`system-check.md`](system-check.md) |
| Inner debug loop (`asp sim` for one module, `asp trace` on a waveform, `asp synth explain`, cached lint) | **Core** | [`commands.md`](commands.md) |
| RTL library (`asp lib`: our cells, vendored PULP `common_cells`/`axi` and the MIT `fable5_llm` fixed-point cells) | **Core** | [`library.md`](library.md) |
| Fit before a link (`asp fit`, `asp fit link`) | Working; classes a kernel as comfortable or at the edge, with the method's measured error | [`fit.md`](fit.md) |
| Floorplan of a task-parallel HLS kernel across the U280's SLRs (`asp floorplan calibrate`, `solve`, `apply`, `check`): task placement in whole or half SLRs, relay stations, a per-SLR or per-task reset tree | Working; floorplanned links have run on the card with both reset trees and with half-SLR slots. Calibrated for the U280 only | [`floorplan.md`](floorplan.md) |
| Card memory plan (`asp memplan`), any xclbin (`asp xclbin`), a unit for another flow (`asp export rtl\|cmodel\|pack`) | Working | [`memplan.md`](memplan.md), [`foreign-xclbin.md`](foreign-xclbin.md), [`export.md`](export.md) |
| Skills and `AGENTS.md` served by the package (`asp skill`) | **Core** | `agentsparse/guide/skilldata/` |
| Harness `memory-path` (unit on an HBM read path, default `hbm_u280_banks2` preset) | **Core**; on Alveo U280 card (4.3 % mean sink error vs `hbm_u280_banks2` over all 114 held-out sink points, bank sweep included) | `agentsparse/harness/memory_path/README.md`, `CALIBRATION.md` |
| Harness `replay` & cell library (`asp replay`, `asp replay emu`) | **Core**; simulation, FPGA/ASAP7 cost, exact bit-sliced GPU netlist emulation, and `tmi` accuracy | `agentsparse/harness/replay/README.md`, [`emulation.md`](emulation.md) |
| Harness `stream` (framed `valid`/`ready` dataflow stage) | **Core**; on Alveo U280 card | `agentsparse/harness/stream/README.md`, `CALIBRATION.md` |
| Harness `operator` & `agentsparse.runtime` (stream in + resident HBM operands + stream out; `golden`, `sim`, `fastsim`, `card` backends; unit-level study harness) | **Core**; its bitstream closes **300 MHz** on U280 (`res_active_cycles` counter); TinyLlama `op_topk_matvec` verified bit-exact across **all 2.19B output words** per run at 3 points; compiled `fastsim` backend 170–290× faster than cocotb `sim` with protocol monitors on in both (about 100× with them off; operator `CALIBRATION.md` §3) | `agentsparse/harness/operator/README.md`, `CALIBRATION.md`, [`design/operator-slot.md`](design/operator-slot.md), [`host-overhead.md`](host-overhead.md) |
| Operator shell: several units in one kernel, engine arrays (`--engines`), the on-card call sequencer (`asp seq`, `--sequencer`) | **Experimental, frozen** (below) | `agentsparse/harness/operator/README.md` |
| Harness `mem-ctrl` (readable model DRAM controller with request/read slots) | **Experimental (model)**; simulation and cost only; reproduces bank-stride trends qualitatively, up to 4× off on short requests | `agentsparse/harness/mem_ctrl/README.md` |
| Algorithm bridge (`tmi capture`, `spec.json`, `check_agreement.py`) | **Core** | [`contracts/bridge.md`](contracts/bridge.md), [`bridge.md`](bridge.md) |
| Landing-spot projections (`asp project`, uncertainty bands) | Working (`u280_hbm_port` reference; 6 literature spots **provisional / optional**) | [`project.md`](project.md), [`landing-spots/`](landing-spots/README.md) |
| Design browser (`asp doc`): netlist schematics, FSMs, waveforms, checked `tour.toml`, GTKWave/Surfer/Yosys exports | **Frozen** (bug fixes only); default pages kept short, detail a click away | [`hwdoc.md`](hwdoc.md) |
| Sharded test runner (`scripts/run_tests.py --tier ci\|merge\|nightly\|card`) & slot guards | **Core** | [`testing.md`](testing.md) |

## Next

- **Composed kernels inside the framework:** a record for a design made of several
  studies' units (which units, at which commits) on the existing tiers, so that a
  co-simulation, a link or a card run of a whole kernel names what it contains; then the
  TAPA compile, co-simulation and link steps as `asp` steps under the host's job slots.
  Today these live in study scripts (weak spots below).
- **Contracts a person can read:** a short form of a study's contract that a researcher can
  judge (the few decisions with stakes, each with its alternatives), beside the full text
  the tools check.
- **An HLS dataflow example in the template:** a two-task `ap_ctrl_hs` + `ap_fifo` design
  with its stall vectors, so the case that most needs the stall check does not start from
  nothing.
- **Netlist emulation v2:** associative saturating accumulators, stateful cells, `tmi capture`
  with netlist cells, and fused compressor-tree kernels ([`emulation.md`](emulation.md)).
- **Site-level permission profiles:** configurable authorization levels in `site.json` rather
  than a single static `.claude/settings.json`.
- **Deferred:** simulator-backed (Ramulator-style) memory backend for hosts without an U280;
  a second FPGA board with a soft DDR controller; a PyTorch custom device type for card
  tensors; multi-input-stream operator slots.

## Known weak spots

- **Few users:** every study so far ran on one host with one site setup. Two fresh agents
  with only the public tree ran studies end to end, and their findings were fixed; no
  person outside the project has installed it from the README on a clean host.
- **Composed kernels are outside the framework.** A study has one flavour and one top.
  There is no record tier for a composed TAPA kernel or for its card runs, and no record
  says "this kernel is these units at these commits"; the evidence ladder has no rung
  between a unit's records and a whole-kernel card run. The decode kernel's flow (TAPA
  compile and co-simulation, link staging, the per-task out-of-context areas table,
  the card job checks and the card-against-reference comparison) lived in its study
  scripts. `asp kernel` reads and checks; it builds nothing.
- **The HLS flavour's first hour without Vitis HLS:** a fresh `--flavor hls` study fails
  `asp doc --check` on the template's HLS walkthrough; `asp regress` without Vitis skips
  the steps that need generated RTL and ends `PASSED WITH GAPS`, so nothing past C
  simulation is checked. The
  template's HLS worked example does not pass Vitis co-simulation. With Vitis, a fresh
  agent ran a two-task HLS study end to end. The public first hour is the RTL flavour.
- **Negative controls, two gaps in the catch rule:** a planted fault that only breaks a
  stream's protocol (a harness record with protocol violations and `bit_exact` true) reads
  NOT CAUGHT, though a protocol checker saw it; a system check that failed only because a
  rounding rule was not exercised (every block exact) reads as a catch.
- **Vendor out-of-context runs are plain:** Vivado OOC synthesis and route take no user
  XDC, no second clock and no directives; an OOC margin says little about a link on a
  multi-SLR shell ([`fit.md`](fit.md)).
- **Contracts are hard for a person to read:** a kernel's contract runs to about a
  thousand lines, too long to judge by reading it.
- **Reports are only as right as their last real use:** the dossier and `asp next` have
  printed lines healthier than the records (a mutation summary that hid survivors, a
  control read as caught on a timing miss); each was found by a study, not by the tests.
- **`asp check` does not probe everything:** not AutoBridge or TAPA, not SymbiYosys or
  z3 in its summary table, and not ASAP7, XRT, the card or a GPU
  ([`site-setup.md`](site-setup.md)).
- **A study's `[build] dir` wins over `ASP_BUILD_DIR`:** by design, but an absolute
  `[build] dir` committed in a study makes two clones share one build directory.
- **Some tests are load-sensitive:** a few formal-proof and timing tests can time out on a
  heavily loaded host and pass when re-run alone ([`testing.md`](testing.md)).
- **A measurement harness, not yet an accelerator platform:** the operator shell gives a
  unit a 256-bit resident read port (about 2 % of the card's HBM bandwidth) and a write
  port; several ports, units and engines in one kernel exist but are frozen (below).
- **Thin timing margins on large kernels:** the operator-harness kernels that closed
  300 MHz ended at +0.04 to +0.05 ns on the kernel clock ([`fit.md`](fit.md), section 4).
- **`asp floorplan solve` is not deterministic:** the solver's optimum is not unique; two
  solves of the same inputs kept every task in the same SLR with the same crossings but
  split the halves differently. A design that must be rebuilt identically should commit
  and apply its solved floorplan ([`floorplan.md`](floorplan.md)).
- **Commit ids without their history:** the commit ids inside shipped example records and
  the cell catalogue refer to pre-release development history that this repository does
  not carry.
- **Style rules can be met by compaction:** modules pass the size ceiling while holding
  several jobs. The opt-in mode for a tightened lint rule (a newer rule's findings shown
  as "not done" until a study opts in) is not built.
- **Provisional landing-spot bands:** Controller latency, queue depth, and H100 TMA in-flight
  limits rely on public specifications and simulator surrogates ([`landing-spots/`](landing-spots/README.md)).
- **Multi-stream HBM bank collisions:** Port-level presets (`hbm_u280_banks2`) do not model
  cross-stream collisions when concurrent streams sit multiples of 16 KiB apart (simulation
  prints a warning; see `memory_path/CALIBRATION.md`).
- **`mem-ctrl` is a model, not vendor IP:** Read-only, with core timings drawn from open
  simulators; use for relative scheduling trends, not absolute latency claims.
- **ASAP7 7 nm caveats ([`asic.md`](asic.md)):** ASAP7 records made before the TT-corner
  liberty area fix carried uncorrected vendor cell areas and should be re-run (TT and SS now
  agree within 1 % routed and 5 % pre-layout). No power grid over FakeRAM macros;
  gate-level activity replay with SRAM macros not yet supported; zero-delay GLS omits
  glitch power; routed area repeats within ~1 % only at a fixed OpenROAD build and corner.
- **Design browser (`asp doc`):** on a large unit (tens of modules) it is slow and its page
  large; dense wiring tops (>220 nodes) and high-fanin FSMs are best read via
  `--export-dir` netlists; Surfer, GTKWave, and `netlistsvg` exports are generated but not
  tested live in those GUI viewers.

## Experimental and frozen

Kept as they are, built and tested as they are, and not extended: each is a roadmap item
to take up again with better tooling. A study should not rest its evidence on them.

- **The on-card call sequencer** (`asp deploy build --sequencer`, `asp seq`,
  `harness/operator/rtl/op_seq*`, `runtime/program.py`): a program of calls run on the
  card without the host between them. Drive calls from the host instead.
- **Several units in one kernel** (engine arrays, `--engines U=N`; units of several
  studies in one kernel, `[harness.kernel]`).
- **The `mem-ctrl` harness** (a model, above) and the archived features of
  [`archived.md`](archived.md).

### Known defects of the call sequencer (not fixed)

- A host soft reset during a sequenced call is let through without being flagged: the
  call's output is zero-filled while the sequencer reports success and the trace holds the
  expected hash.
- The host gate can pass a second write-data beat with no address on pipelined
  AXI-Lite writes, and can lower write-valid without a handshake; its property file
  assumes one write at a time, and the composed proof checks none of its outputs.
- The trace can hold a wrong error code and a stale configuration hash when a run is
  aborted while the hash unit is busy, or when a run starts while an earlier hash is still
  being computed; the hash unit's overrun flag clears only on a full reset.
- A program compiled with explicit bindings skips the check that a write burst does not
  cross a 4 KiB page.
- The host runner: a run with `load=False` can execute another program loaded since; the
  operand table is written at a fixed address whatever table size the build has; an
  engine bitstream is walked with the program's engine count instead of the build's; the
  caller's initial values are changed in place, and too many are not refused.
- An out-of-range entry address is truncated and runs from the wrong record instead of
  halting with a PC error.
- The wait stage ignores bus errors while aborting and draining a call, and the drain
  has no time limit: an error or a hung memory port can lock the sequencer.
- The program-run record leaves out the hash-chain check and the overrun flag, so a run
  that lost a hash can be recorded as passing.
- The RTL and the golden model disagree on: table indices past the loaded table (stale
  memory is read), the largest table size (its last index is the "none" index), write
  offsets that are not word-aligned, and program-address wrap when the table and record
  address widths differ; suspected: the 32-bit token counter wraps where the model's
  does not.
- The call counter also counts refused and aborted calls. Suspected: the trace stops
  after 2^32 - 1 calls; the host gate matches the soft-reset register by byte address
  rather than word.
- Proof coverage is partial: half of the sequencer's modules (8 of 16) have no property
  file, checker state is not reset, and some modules are proven at one narrow parameter
  point only; suspected: several assumptions are never discharged by another proof.
