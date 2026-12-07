# Package map

How the `agentsparse` package is laid out, for a reader of the code or a contributor. Each
subpackage is one `asp` command or a group of them; the page named beside it is its user
documentation.

- `agentsparse/cli.py`, `study.py`: the `asp` entry point, `study.toml`, and parameter
  resolution; `exits.py`: the exit codes the tool-running commands share
  ([`commands.md`](commands.md)).
- `flow/`: `asp check`, `new`, `regress`, `sweep`, `synth`, `sim`, `trace`, `fit`, `slots`:
  parameter mirror, cocotb and Vitis runners, sweeps, one module's bench and its waveform,
  the fit check before a link ([`fit.md`](fit.md)), the host's job slots
  ([`site-setup.md`](site-setup.md)); runners in [`testbench.md`](testbench.md).
- `floorplan/`: `asp floorplan calibrate|solve|apply`: an open multi-SLR floorplan for a
  Vitis link (platform model from a routed checkpoint, AutoBridge with CBC, a TAPA top
  rewritten with the helper modules of `floorplan/rtl/`; [`floorplan.md`](floorplan.md)).
- `lint/`: `asp lint`: SystemVerilog / HLS style rules, header grammar, golden mirror, and
  the schedule scan of an HLS build (`asp lint --rules`, `--hls-build`).
- `results/`: append-only records API, validator, pairing, and queries (`asp results`).
- `verify/`: `asp gls`, `asp mutate`, `asp equiv`, `asp prove`
  ([`verification.md`](verification.md)).
- `asic/`: `asp asic`: ASAP7 7 nm synthesis, OpenROAD place-and-route, activity power
  ([`asic.md`](asic.md)).
- `harness/lib/`: the RTL library (`asp lib`: our primitives such as `asp_fifo`,
  `asp_ram_sdp`, `asp_width`, vendored PULP cells, and the MIT `fable5_llm` fixed-point
  cells `fx_recip`, `fx_rsqrt`, `fx_silu`) and protocol monitors ([`library.md`](library.md),
  `agentsparse/harness/lib/walkthrough.md`).
- `harness/{memory_path,stream,operator,mem_ctrl,replay,cells,stall}/` and `runtime/`: the
  five landing-spot harnesses (`asp harness`, `asp deploy`, `asp replay`), the HLS stall
  bench (`asp harness stall`), the arithmetic-cell library ([`emulation.md`](emulation.md)),
  and the Python/sim/card operator runtime ([`host-overhead.md`](host-overhead.md)). The
  operator shell's call sequencer (`asp seq`) and several units in one kernel (engine
  arrays) are experimental and frozen ([`ROADMAP.md`](ROADMAP.md)).
- `kernel/`: `asp kernel streams|units`: a kernel's stream layouts as checked data and the
  state of each unit at its pin (reading and checking only).
- `bridge/`: tensor captures, quantization checks, and testbench replay (`asp bridge`;
  [`bridge.md`](bridge.md)); a whole kernel's per-step state against its emulator
  (`asp bridge system`; [`system-check.md`](system-check.md)).
- `guide/`: `asp next`: deterministic study-phase advisor; `asp skill`: the study's skills
  and `AGENTS.md`, served by the package.
- `project/`, `dossier/`: landing-spot projections (`asp project`; [`project.md`](project.md),
  [`landing-spots/`](landing-spots/README.md)) and two-part feasibility reports
  (`asp dossier`; [`dossier.md`](dossier.md), [`reading-a-dossier.md`](reading-a-dossier.md)).
- `hwdoc/`, `browser/`: `asp doc`: the design checked against its prose and the exports for
  standard viewers (`hwdoc`), and the design browser page (`browser`, optional):
  netlist-derived schematics, FSMs, waveforms, and checked tours ([`hwdoc.md`](hwdoc.md)).
- `memplan/`: `asp memplan`: residents placed on the card's memories, capacity and the
  bandwidth ceiling ([`memplan.md`](memplan.md)).
- `foreign/`: `asp xclbin`: read, check and run any xclbin, ours or foreign
  ([`foreign-xclbin.md`](foreign-xclbin.md)).
- `export/`: `asp export`: a unit's RTL closure or Verilated C++ model for another flow,
  and a TAPA kernel packed with our RTL in place of its custom-RTL tasks
  ([`export.md`](export.md)).
- `hwtools/`, `estimators/`: the one place a tool is started (`hwtools/launch.py`,
  [`tools.md`](tools.md)), structured-JSON tool wrappers and calibrated HBM pricing
  ([`tool-results.md`](tool-results.md), [`site-setup.md`](site-setup.md)).
