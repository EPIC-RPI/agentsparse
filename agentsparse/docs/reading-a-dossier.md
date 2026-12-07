# Reading a dossier: the reviewer's guide

`asp dossier` (add `--html` for self-contained HTML) emits two paired documents from a
study's Markdown files, module headers, and `results/records.jsonl`:

1. **`dossier.md` (the one-page brief, ~60–80 lines):** four-line study header + gate/health
   banner, the headline **Trade-off** table (and `dossier-tradeoff.svg` when a task metric
   pairs with a cost/behaviour ratio across ≥2 points), per-question status against the
   contract's evidence plan, and **What was not shown**.
2. **`audit.md` (the full lookup audit):** every question in full, every link's tables grouped
   by `(tier, estimated, model, scope, workload)`, tier-fidelity ratios split by memory
   preset, the module walkthrough/lint index, waivers and provisional assumptions, record
   health, dated decisions, and every record (`#r-<id>`).

Every number in `dossier.md` and `audit.md` is computed directly from `results/records.jsonl`
and cites the short hex ID of the record that produced it.

## 1. Check the header & gates first

Before reading any number in the trade-off table, read the top six lines of `dossier.md`:

- **Contract status:** `Contract **approved**` means a human signed off `contract.md`;
  `approved by the agent only` (`approved-by-agent`) or `draft` means the interface,
  baseline, and shortcuts were **invented by the agent and not yet ratified by a human**.
- **Health banner** (shown whenever non-zero): counts failed runs (every one, saying how
  many the author cites as negative results), stale records, dirty-tree records, card runs
  with an UNVERIFIED identity (left out of the table), engine runs that ran an earlier
  revision, and retractions, linking directly to `audit.md#health`. Under it, *may be stale*
  is said in one clause (something the record consumed changed after its commit) and the
  count is split by cause: a source file of the design, its parameters or settings, a
  record it cites. Records from older commits whose inputs did not change are not counted.
- **`ok`:** the dossier reads a cost record as failed when its setup or hold slack is
  negative or it has DRC violations, whatever its producer wrote: older route and
  synthesis records (and the replay harness's FPGA records) wrote `ok: true` whenever the
  flow finished, current ASIC and FPGA flow producers write `ok: false` for missed timing.
  Such records are listed under record health and never paired.
- **What was not shown** (bottom of `dossier.md`): lists unanswered questions, tiers below
  the brief's plan, unrun ASIC/card flows, estimated-only columns, provisional landing spots,
  and unclosed *provisional* contract assumptions.

## 2. Marks in the trade-off table

Every cell in `dossier.md`'s Trade-off table carries zero or more single-character marks
explaining provenance or comparability caveats:

| Mark | Meaning | What to check in `audit.md` |
|---|---|---|
| `~` | **Estimated** (`estimated: true`) | Produced by a model, open synthesis estimate, pre-layout ASAP7 (`synth_asic`), vectorless power, or projection rather than measurement |
| `‡` | **Provisional landing spot** | Re-priced at a `provisional` spot (`spots/*.toml`) whose controller/engine parameters come from literature or simulator surrogates |
| `✗` | **Cited negative result** (`ok: false`) | A failed run (e.g. missed timing) explicitly cited by ID in `decisions.md` or `verdict.md` |
| `†` | **Stale** | An RTL, golden-model, `spec.json`, or `study.toml` input consumed by this record changed between `source.commit` and `HEAD` |
| `°` | **Dirty tree** (`source.dirty`, `tools.unit_study_dirty` or `tools.injector_dirty` true) | Recorded while tracked study files, the engine's unit study or the injector had uncommitted edits (cannot be reproduced cleanly from a commit) |
| `≠` | **Unlike baseline** | Candidate/baseline ratio pairs records that differ in tool version, package version, workload, or a non-row parameter (details printed below the table) |
| `·` | **Point projection (no band)** | A projection record carrying a single nominal value with no low/high uncertainty range |
| `≈` | **Within flow spread** | An ASAP7 routed area less than 2 % from its baseline: the flow's run-to-run floorplan noise (`docs/asic.md` §3), not a difference. No other tier states a spread, so nothing else is marked |
| `n=3` | **Mean over seeds** | The point was run at several seeds (`seed`); the cell is their mean and the count. `asp results table --group-by seed --agg mean,min,max` gives the spread |
| *inconclusive* | **Band crosses `1.0×`** | Landing-spot speedup band `[speedup_low .. speedup_high]` contains `1.0` (nominal speedup is suppressed) |

Also check the footnotes directly beneath the Trade-off table: if accuracy was evaluated at
full layer width (`N_OUT = 2048`) while RTL synthesis was built at a reduced slice (`N_OUT =
16`), the footnote states that a row combines two parameterisations. A column's choice of
a parameter the table does not name follows the value the cells already shown were
measured at, so a row is one design point where the records allow it. A power column is
followed by a line saying that power alone is not energy and which column holds the time
per element or vector (or that the table holds none). Evidence-plan points that only
records without the question's metrics state are named as *Not rows*.

A study with `[baseline] match = "<metric>"` (`docs/contracts/study.md`, Baselines) gets
a matched table instead: each baseline point and below it the candidates paired with it at
the nearest value of that metric within the stated tolerance, the task metric with its
change and the match metric with its gap.

In the Questions table, a question whose plan points no record sits at, or whose records
pool several unrelated sweeps with no plan points, gets no range ("not summarised"); a
question with no record under its planned link names the records filed under another.

## 3. Measured vs estimated, in one table

| Tier / record class | `estimated` field | Dossier mark | Why |
|---|---|---|---|
| `model` (`behaviour`), `est_fpga`, `projection` | **Always `true`** | `~` (and `‡` on provisional spots) | Analytical equations (`hbm_pricing`, landing spots) or technology-mapped Yosys estimate (`synth_xilinx` LUT error can be ±25–46 %) |
| `synth_asic` (ASAP7 Yosys + OpenSTA) | **Always `true`** | `~` | Pre-layout netlist with **zero wire parasitics** and pre-buffer sizing (pre-layout area and slack are not a bound on the routed ones: `docs/asic.md` §3) |
| Power at `default-activity`, or `rtl:`/`gate:` with `activity_coverage < 0.90` | **`true`** | `~` | Vectorless toggle defaults can invert design rankings; low-coverage VCD annotation leaves ≥10 % of pins unannotated |
| ASAP7 with black-boxed submodules, FakeRAM flop fallback, or gate-replay mismatch | **`true`** | `~` | Missing macro area, unmapped SRAM macro, or mismatched post-route activity stimulus (`docs/asic.md`) |
| HLS `csynth` resource estimates | `true` in budget checks | `~` | Pre-RTL HLS estimates routinely differ by ~2× on LUTs vs Vivado post-route |
| `sim_rtl`, `sim_c`, `cosim`, `sim_gate` | `false` | none | Cycle-stepped simulation against the Python golden model |
| `synth_fpga`, `route_fpga` (area/timing) | `false` | none | Vivado OOC synthesis / place-and-route at `[target] clk_mhz` |
| `route_asic` (area/timing; `gate:`/`rtl:` power with coverage ≥ 0.90) | `false` | none | OpenROAD post-route DEF/SPEF + OpenSTA |
| `fpga` (Alveo U280 card), `eval` (GPU injector) | `false` | none | Hardware execution on the U280 card or `lm-eval` task run on the GPU |

## 4. Domain caveats when judging numbers

1. **What verification proves (`docs/verification.md`):** Passing `sim_rtl` proves only what
   the testbench drove against the golden function (`G5`: inspect `tb/` to confirm expected
   outputs come from `model/`, never re-derived). Check `audit.md` §2 for `asp mutate`
   survivors (weak assertions) and `asp gls` (`sim_gate`).
2. **Out-of-context FPGA optimism:** Standalone Vivado OOC (`synth_fpga`, `route_fpga`) wires
   no shell interconnect or HBM SmartConnect; LUTs/routing are ~10–30 % optimistic vs full
   chip, and linking into the U280 shell typically costs **0.35–0.47 ns of WNS** (any OOC WNS
   below `+0.35 ns` is flagged with a platform-margin warning).
3. **ASAP7 7 nm resolution (`docs/asic.md`):** Within one OpenROAD version and corner, routed
   area repeats within **~1 %** — differences smaller than ~1–2 % are placement noise, not
   architectural savings. Since the TT liberty correction, TT and SS agree within about 1 %
   routed and 5 % pre-layout on the open studies; across tool versions compare nothing
   without re-running both sides. *(Note: ASAP7 TT runs recorded before 2026-11-21 used
   uncorrected vendor liberty cell areas and `CKINVDC` timing and overstate area; check
   SS-corner or post-fix TT records.)*
4. **Simulation vs card fidelity by harness (`audit.md` §6 & `<harness>/CALIBRATION.md`):**
   - **`memory-path`:** Default `hbm_u280_banks2` matches U280 `sink` within **4.3 %** mean
     $|\text{sim}/\text{card}-1|$ over all 114 held-out sink points (bank sweep included) (`0.98` geomean), ~13 % pessimistic on 1-beat
     gathers; **multi-stream 16 KiB bank collisions** (1–14 % card loss) and `drain` write
     turnaround (1.24–1.59× slower on card) are unmodelled.
   - **`stream`:** Matches card `sink` and throttled runs within **0.3 %** on read-bound /
     compute-bound jobs; card write-back caps near ~0.8 beats/cycle.
   - **`operator`:** Bit-exact across 2.19B output words/run at 300 MHz; hardware `busy_cycles`
     track kernel simulation closely, whereas `wall_*_us` includes PCIe/XRT overhead and is
     never a speed claim (`docs/host-overhead.md`).
   - **`mem-ctrl`:** Standalone model controller only (no card path); reproduces bank-stride
     trends qualitatively but can be up to 4× off on short-burst absolute efficiency.
5. **Inspecting the hardware (`design.html` + `walkthrough.md`):** Open `design.html`
   ([`docs/hwdoc.md`](hwdoc.md)) beside `walkthrough.md`. Every schematic and FSM is
   extracted from Yosys elaboration of the actual RTL, not drawn by the author, and `asp doc
   --check` verifies every prose backtick reference and `tour.toml` claim.
