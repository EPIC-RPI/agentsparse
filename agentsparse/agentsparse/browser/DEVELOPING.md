# Developing the design browser (`agentsparse.browser`, `asp doc`)

Developer reference for `agentsparse/browser/` and the core it builds on,
`agentsparse/hwdoc/` (`--check`, elaboration, references, exports; `docs/hwdoc.md` section
7 says which piece is which). Reader documentation lives in
[`docs/hwdoc.md`](../../docs/hwdoc.md).

## 1. Freeze policy (2026-11-20)

The built-in viewer is **frozen** (bug fixes only):

- **Frozen modules:** elaboration (`elab.py`), block diagrams, placement, and orthogonal
  routing (`diagram.py`, `layout.py`, `route.py`, `svg.py`), state machines (`fsm.py`), word/gate/column
  logic views and evaluator (`logic.py`, `opview.py`, `symbols.py`, `gates.py`, `arith.py`,
  `logicdoc.py`, `logicpage.py`), VCD waveform extraction and structure binding (`vcd.py`,
  `wave.py`, `bind.py`, `behaviour.py`), HLS stage cards (`hls.py`), and client-side JS
  viewers (`data/page.js`).
- **Out of scope (hand off to external viewers via `--export-dir` instead):** legibility
  heuristics for >25-port harness tops; HLS dataflow-graph synthesis; bundling client-side JS
  schematic/simulation engines (`netlistsvg`, `elkjs`, `d3-hwschematic`, `DigitalJS`); FST/GHW
  decoders, multi-cursor waveform math, or raising the 6,000-cell / 220-node operator-view
  ceiling.
- **Open for maintenance:** `tour.py` claim vocabulary, `export.py` viewer formats, and
  cross-links to `dossier.html` / `audit.html`.

## 2. What is derived vs authored

| Element | Pipeline source | Kind |
|---|---|---|
| Hierarchy & instance parameters | Yosys `hierarchy -top` at effective point `PARAMS` | Derived |
| Block diagram boxes, nets, widths, registers, library RAM shapes | Yosys `proc; memory_collect; opt_dff; write_json` walked bit by bit | Derived |
| Interface bands (`⇄`) | Header `Interfaces:` (`I1–I4`) collapsed only when all ports share one netlist peer | Derived from checked tag |
| Word-level operator schematic & live values | Yosys `proc; memory_collect; opt_expr; opt_clean; wreduce; opt_clean` + `logic.evaluate` / `page.js` | Derived (trace-checked) |
| Generic gate cones, counts & column profiles | Yosys `techmap; opt_expr; opt_clean` (`src` attribution) + `abc -g AND,OR,XOR,MUX` totals | Derived |
| Exhaustive cell error map | Sidecar Python twin vs operator netlist over all ≤16-bit input pairs | Derived |
| FSM transition graph & table | Second Yosys pass with enum state regs marked `fsm_encoding="auto"` → `fsm_detect; fsm_extract` | Derived |
| Waveforms, windowing & observed latency | `VERILATOR_TRACE=1`, `COCOTB_RANDOM_SEED=1`, split via `results.xml` test timestamps | Derived |
| Module headers, `walkthrough.md`, `brief.md`, `verdict.md`, `tour.toml` | Study files | Authored (`walkthrough.md` & `tour.toml` verified by `--check`) |

## 3. Placement, orthogonal routing & page-size budgets

- **Placement (`layout.py`):** Uses Graphviz `dot` (`tools.dot` in `site.json`, then `PATH`)
  with fixed-cell HTML table geometry (`weight=0, minlen=0` on control edges so data flows
  left-to-right). Falls back to a pure-Python longest-path + barycentre layered placer when
  `dot` is absent (`--layout layered`).
- **Orthogonal channel router (`route.py`):** Replaces Graphviz `splines=ortho` (which
  detaches port anchors and labels). Routes horizontal/vertical segments with shared fan-out
  and fan-in trunks, junction dots, distinct vertical channel tracks (re-running `dot` with
  wider `ranksep` on channel overflow), and collision-free horizontal width labels. FSM
  diagrams retain curved edges (`splines=ortho` detaches transition guards).
- **Size budgets:**
  - Operator view: ≤6,000 word-level cells, ≤220 nodes after loop folding (`×N`, `chain ×N`,
    `tree ×N`).
  - Gate cones: ≤160 gates/cone, ≤40 cones/module, 100 KiB/module, 300 KiB/page (tour-referenced
    cones prioritized).
  - Waveforms: ≤1,024 cycles kept whole, else `[−6, +14]` event windows up to 384 cycles;
    64 KiB/test, 256 KiB/module, 2 MiB/page (VCD files >256 MiB deleted after extraction unless
    `--keep-vcd` is raised). Measured `design.html` sizes with tours and `--waves`: ~0.87 MiB
    (an approximate-multiplier study) to ~1.78 MiB (a top-k matrix-vector study).

## 4. Why third-party JS viewers are exported, not vendored

Evaluated against npm releases (2026-11-20):

- **`netlistsvg 1.0.2`:** MIT skin, **1.47 MB** + **`elkjs` 8.2 MB** (**EPL-2.0 / GPL-3.0**
  copyleft friction in an Apache-2.0 repo); requires Node/npm build and browser-side layout
  (breaking cross-browser byte-determinism). Supported instead as an optional external CLI
  export via `site.json` `tools.netlistsvg`.
- **`d3-hwschematic 0.1.6`:** **EPL-1.0**, **0.13 MB** + `d3 v6` + `elkjs` (8.2 MB) + custom
  JSON converter + Node build.
- **`DigitalJS 0.14.2`:** BSD-2-Clause, **14.6 MB** unpacked (`JointJS` + `jQuery` + `elkjs`),
  disconnected from cocotb VCD traces.

## 5. Encoded Yosys, Verilator & evaluator pitfalls

- **Parameterised child names:** Yosys renames parameterised instances to
  `$paramod$<hash>\name`; recover source names via `hdlname` and `parameter_default_values`
  (never assume `$` means a primitive).
- **Register naming & array folding:** Name flip-flops by the net matching `Q` bits exactly
  (preferring `*_q`); fold constant-indexed `acc_q[0..15]` back into one 16-element array.
- **Header parentheticals:** Semicolons inside `(...)` notes of `Interfaces:` are rejoined at
  parenthesis depth 0; `r*cfg_chunks` inside a note is not a port glob.
- **Verilator VCD quirks:** Ignore duplicate top ports under `$rootio`; normalize `name(3)`
  array syntax to `name[3]`; align `bench.mark` timestamps (taken after falling edges) to the
  next rising edge.
- **Loop-fold keys (`wreduce`):** `wreduce` shrinks constant operand `B_WIDTH` per loop index
  (`in_mag == b`); fold keys ignore constant-operand widths (`b == 0` maps to `$logic_not` and
  draws separately).
- **Preserving reset/enable muxes & `src` tags:** Operator views omit `opt_dff` so `proc`'s
  reset/enable `$mux` cells map cleanly onto register pins without synthetic inverters; gate
  cones read `techmap` + `opt_clean` (without `-purge`) before `abc` strips net names and `src`.
- **Guarded `$mux` evaluation:** A `$mux` resolves whenever its selected input is known even
  if the unselected branch divides by zero; `tests/` cross-check `logic.evaluate` against
  Yosys `eval` (`ConstEval`).

## 6. Python API & writing tours

```python
from agentsparse import hwdoc
from agentsparse.hwdoc import elab, export
from agentsparse.browser import gates, logic, opview, tour

site = hwdoc.build_study(root, overrides={"K": 32}, waves=True)
assert not site.problems                     # [Unresolved(where, text, reason)]
html = hwdoc.render(site)
hwdoc.export_site(site, root / "design.html")

nets = logic.run(sources, top, include_dirs, work)   # {"op", "gate", "abc"}
mod = logic.read(nets["op"])[key]
ov = opview.build(mod, name, design_names, headers)
gv = gates.analyse(logic.read(nets["gate"])[key], None, ["low_or"], name)
val = tour.param_value("N_BINS * CNT_W", {"N_BINS": 129, "CNT_W": 13})
```

Tour authoring checklist (`tour.toml`): (1) assume RISC-V pipeline literacy — explain the
domain trick, not `valid`/`ready`; (2) open on the dossier's headline trade-off; (3) pick the
view matching the question (`blocks` → state/bandwidth, `fsm` → control phases, `operators` →
loop unrolling/values, `columns`/`gates` → bit-slice carry cost, `waveform` → cycle-level
stalls/ties); (4) show adversarial inputs (`-1 × -1`); (5) anchor on events and parameter
expressions rather than raw cycle numbers; (6) pass `asp doc --check --waves` with zero
problems.
