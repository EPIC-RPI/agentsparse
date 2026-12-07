# The design browser (`asp doc`)

`asp doc` generates one offline, deterministic, self-contained HTML page (`design.html` in
the study root) so a researcher can understand and audit the hardware an agent wrote.
**Every block diagram, state machine, logic schematic, column profile, and waveform is
derived directly from Yosys elaboration and simulation of the source** — never drawn by the
agent — while authored prose (`walkthrough.md`, header tags, `tour.toml`) is checked
mechanically against that structure.

*(Developer internals, routing algorithms, Yosys/VCD pitfalls, Python APIs, and the feature
freeze live in [`agentsparse/browser/DEVELOPING.md`](../agentsparse/browser/DEVELOPING.md); the
core/browser split is section 7.)*

## 1. Commands

```bash
asp doc                                   # build design.html at the study's base point
asp doc --set K=32 --out k32.html         # build at an overridden parameter point
asp doc --waves                           # simulate testbenches and embed per-test waveforms
asp doc --check                           # verify walkthrough backticks, headers, and tour.toml
asp doc --check --waves                   # + check Latency: expressions and trace-backed tour claims
asp doc --harness-cell hw/rtl/my_cell.toml  # replay study: include the core with the cell
asp doc --export-dir DIR                  # export Yosys JSON / .gtkw / .sucl (default build/hwdoc/export)
asp doc --public                          # refuse private studies or private records
```

A study with no RTL source yet (a phase before the modules) gets no page: `asp doc` prints
`no hardware yet: the module plan (contract.md) lists N module(s), none written` and exits
0. A file listed both by the design and by `[harness] sources` is read once.

`design.html` opens directly from `file://` with zero network requests, supports light and
dark themes, prints all modules when JavaScript is disabled, and links every record ID to
`dossier.html` / `audit.html` when generated alongside `asp dossier --html`.

## 2. Reading block diagrams & state machines

- **Boxes & hierarchy:** Child instances show module name, instance name, and `Function:`
  summary (click to navigate; dashed border = no standalone hardware test on record).
  Pentagons on the left/right are module inputs/outputs; clocked boxes are local `_q`
  registers (`width · rst`); stacked boxes are `harness/lib/` memories (`depth × width`).
- **Wires & control dimming:** Solid lines are direct wires; dashed lines traverse local
  combinational logic; pale bands group `Interfaces:` ports (`I1–I4` of
  `docs/contracts/hardware-style.md`) when all members connect to the same peer. Single-bit
  and enum-state control nets are dimmed by default (toggle *dimmed / shown / hidden* above
  the canvas; full **Instances**, **Ports**, and **State** tables always appear below).
- **State machines:** Enum-typed registers (`S7`) are extracted through Yosys `fsm_extract`
  into state-transition diagrams and tables beside the block diagram (never guessed when
  Yosys declines extraction).

## 3. Logic views (`operators`, `gates`, `columns`)

Every module containing logic gets tabs over its structure panel (leaf modules open on
`operators`, hierarchical modules on `blocks`):

- **`operators`:** Word-level Yosys netlist before technology mapping — IEEE gate symbols,
  trapezoid muxes, arithmetic circles, clocked registers, and loop folds (`×N`, `chain ×N`,
  `tree ×N` up to 6,000 cells / 220 folded nodes). Type operand values (`93`, `-58`, `0x1f`)
  or click a waveform cycle to evaluate every wire live (`--check --waves` verifies evaluator
  parity against simulated traces).
- **`gates`:** Generic Yosys `techmap` cones (≤160 gates per local cone) plus `abc` gate
  totals for structural inspection — explicitly **not** Vivado LUTs or ASAP7 cells (measured
  cost records appear beside the panel).
- **`columns`:** For ≤16-bit combinational arithmetic modules or cells with a `.toml`
  sidecar: bit-column gate depth/count profiles (`bit 0` on the right) and an exhaustive
  2D **error map** comparing the netlist and Python twin over all operand pairs.

## 4. Per-test waveforms (`--waves`) & latency checks

With `--waves`, each module's cocotb testbench runs with `VERILATOR_TRACE=1` (`COCOTB_RANDOM_SEED=1`):

- **Time tied to structure:** Clicking a cycle (`←`/`→`, `Shift` for next event, `dock` to
  pin) lights active transfers (green) and stalls (amber) on the block diagram, highlights
  the active FSM state/transition, and populates live values across ports and operators.
- **Measured vs declared `Latency:`:** Evaluates machine-readable `Latency:` expressions
  (`hardware-style.md` `L1–L2`, anchored by `bench.mark(...)` or the first transaction)
  against the simulated trace; mismatches fail `asp doc --check --waves`.

## 5. Guided tours (`tour.toml`)

An optional `tour.toml` beside `study.toml` walks a reviewer through 4–8 causal steps
(`#tour/<id>`), each bound to one module and view, spotlighting key signals, citing active
records, and asserting machine-checked claims (`<= 320` chars and `<= 2` sentences per
`notice`, with **every number backed** by a claim, parameter, module width, or cited record):

| Claim `kind` | Asserts | Checked against |
|---|---|---|
| `signal_at` / `signal_hold` | Signal value at `anchor + offset`, or held for `cycles` | Simulated trace (`--waves`) |
| `event_span` / `count_in_span` | Cycle span between events, or cycles `when` holds | Simulated trace (`--waves`) |
| `eval_wire` | Net evaluates to `value` from `operands` or trace anchor | Word-level netlist evaluator |
| `op_fold` / `reg_bits` | Operator cell/fold count, or register bit dimensions | Elaborated / word-level netlist |
| `gate_cone` / `column_cone` | Gate count, depth, and cell types on a cone or bit slice | Generic gate netlist |
| `fsm_transition` | `from -> to` transition exists and condition mentions signals | Extracted FSM table |
| `record_metric` | Cited active, non-stale record's metric matches `value` | `results/records.jsonl` |

## 6. Prose checks (`asp doc --check`) & viewer exports

- **`--check` rules:** Every backticked identifier, dotted path (`u_sel.en`,
  `module.instance`), slice (`acc_q[3]`), or study file/function reference
  (`hw/rtl/foo.sv:20`, `model/foo.py::bar`) in `walkthrough.md` must resolve: a module of
  the design (library cells it instantiates included), an instance (in any module), a port,
  signal, register, parameter, state or named block (`gen_max`) of a module,
  `model/config.py`, the golden model's definitions and the names it imports or calls on a
  module it loaded (the injector's `attend_frame`), the study's files, or a page of the
  framework's `docs/` (`hardware-style.md`).
- **What `--check` runs:** the core check (yosys elaboration, hierarchy kept; nothing is
  synthesized: seconds to a minute on a 100k-LUT design). The design browser's build runs
  instead when the study has a `tour.toml` (its claims are checked on the logic views,
  which synthesize each module), with `--waves`, or for an HLS study; `--core` forces the
  core check (the tour is then not checked, and said).
- **Standard viewer exports (`build/hwdoc/export/`):** Writes per-module
  `netlist/<mod>.yosys.json`, per-test GTKWave `waves/<mod>__<test>.gtkw` (with enum state
  filters and markers) and Surfer `.sucl` / `.surf.ron` files, plus optional
  `schematics/<mod>.netlistsvg.svg` when `tools.netlistsvg` is configured in `site.json`.

## 7. The core and the browser (two packages)

`asp doc` is two pieces with one direction of dependency:

| Piece | Package | Needs | What it gives |
|---|---|---|---|
| core | `agentsparse.hwdoc` (`inputs`, `elab`, `refs`, `interfaces`, `check`, `export`, `vcd`, `highlight`, `cli`) | yosys | `asp doc --check` (prose references, a module without its walkthrough section, an `Interfaces:` name that is not a port); the exports (yosys JSON per module, netlistsvg schematics); the VCD reader |
| design browser | `agentsparse.browser` (diagrams, layout and routing, SVG, logic views, state machines, waveforms, the guided tour, the page) | the core | `design.html`; with it installed, `asp doc --check` also checks `tour.toml`'s claims, and with `--waves` the traces and the GTKWave/Surfer save files |

The core never imports the browser at module level: `hwdoc.browser_available()` says
whether it is there, and `asp doc` (writing a page) without it exits 3, a gap, as for a
missing tool. `asp doc --check` without it runs the core check and says on stderr what it
did not check (`tour.toml`). The browser's interface (what it takes and what it gives) is
in `agentsparse/browser/__init__.py`; the browser calls the core's elaboration, resolver
and prose check, so both report the same problems on what the core checks
(`tests/test_hwdoc_core.py`). A distribution of the package may leave `agentsparse/browser`
out; nothing else changes.
