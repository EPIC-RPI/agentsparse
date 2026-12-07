# Core, experimental, and archived features

## 1. Should I use it in a study? (One table)

| Component / feature | Status | Guidance for a study | Where |
|---|---|---|---|
| **RTL study flow (`--flavor rtl`), lint, records & dossier** | **Core** | Default path for every hardware unit study | `docs/getting-started.md`, `docs/commands.md` |
| **Harnesses `memory-path`, `stream`, `operator`, `replay` (+ `cells`)** | **Core** | Calibrated against the Alveo U280 (`replay` against GPU + ASAP7/Vivado) | `docs/harnesses.md` |
| **Netlist GPU emulation (`asp replay emu`, `tmi emu`)** | **Core (cells)** | Preferred path for model-scale accuracy of stateless combinational cells | `docs/emulation.md` |
| **ASAP7 7 nm flow (`asp asic`)** | **Working (with limits)** | Use when the brief asks an ASIC area, fmax, or activity-power question; respect ~1 % floorplan noise and macro limits | `docs/asic.md` |
| **Design browser (`asp doc`)** | **Frozen** | Generates `design.html` and checks `walkthrough.md` / `tour.toml`; bug fixes only | `docs/hwdoc.md` |
| **Reference projection (`u280_hbm_port` / `request_pricing`)** | **Working** | Analytical HBM port pricing calibrated to the U280 | `docs/project.md` |
| **Provisional landing spots (`nvidia_tma_h100`, `cxl_type3_expander`, ...)** | **Experimental / optional** | Skip in a first study; bands show *what would have to be measured*, not forecasts | `docs/project.md`, `docs/landing-spots/` |
| **Harness `mem-ctrl`** | **Experimental (model)** | Readable model DRAM controller for scheduler/slot trends only; no card path, not timing-closed at full DRAM rate | `agentsparse/harness/mem_ctrl/README.md` |
| **Operator shell: on-card call sequencer (`asp seq`, `--sequencer`), engine arrays (`--engines`), several studies' units in one kernel (`[harness.kernel]`)** | **Experimental, frozen** | Not extended, known defects (sequencer) listed in `docs/ROADMAP.md`; do not rest a study's evidence on them; drive calls from the host | `docs/ROADMAP.md`, `agentsparse/harness/operator/README.md` |
| **HLS study flow (`--flavor hls`)** | **Experimental** | Needs Vitis HLS. A fresh agent ran a two-task HLS study end to end with it; without Vitis a fresh `hls` study fails `asp doc --check` and `asp regress` ends FAILED at `sim_rtl`, and the template's worked example does not pass Vitis co-simulation (`docs/ROADMAP.md`, known weak spots) | `../agentsparse-hw-template/README.md` |
| **`kernel-slot`, `[seam]`, `Allo`, `Bambu`, `FireSim`, `T0–T4`** | **Archived** | Do not use in new studies (details below) | below |

---

## 2. Archived features & retired vocabulary

The items below come from earlier versions of the framework or exploratory wrappers. Small compatibility
hooks remain where tests or archived artifacts load them, **but no new study or documentation
should use them**.

### `kernel-slot` and `[seam]` (`arch.json`)

An early integration mode for slotting a custom compute unit into a fixed 4-CU Vitis
attention accelerator (an earlier design of ours, not published) via a `[seam]` section in `study.toml` and
an architecture budget manifest (`docs/arch-manifest.md`, `docs/examples/arch_u280_attention.json`).
Superseded by the five self-contained landing-spot harnesses (`memory-path`, `stream`,
`operator`, `mem-ctrl`, `replay`; see `docs/harnesses.md`).

### `Allo` template flavor

The pre-1.0 `agentsparse-hw-template` carried a third flavor (`flavors/allo/`) compiling
Python/Allo schedules to Vitis HLS C++. Removed when the template became the thin `rtl` +
`hls` skeleton (`study.md`): on the worked `sparsify` example, Allo buffered whole arrays on
chip (2.6× LUT and 15× BRAM overhead against our direct HLS version) and coupled studies
to a custom LLVM build. The pre-1.0 flavours are not part of this release;
`asp new --flavor allo` is refused.

### `PandA Bambu` (`hwtools.bambu`, removed)

`agentsparse.hwtools.bambu` wrapped the open-source PandA Bambu C++-to-Verilog HLS compiler
(`site.json` key `tools.bambu`). No study flavor, harness or command called it, and its
reported area/fmax figures were internal library estimates rather than static timing
analysis. It was removed with its tests. What running it taught us, in short: its Clang
targets a 32-bit memory model (a host without 32-bit glibc headers needs a `stubs-32.h`
shim), Vitis-style interface pragmas are honoured only before the function, ASAP7 mapping
needs `--reset-type=sync`, and its fmax and area are library estimates, not timing: run its
Verilog through yosys, OpenSTA or Vivado for those.

### `FireSim` (`hwtools.firesim`, removed)

`agentsparse.hwtools.firesim` checked `firesim_root` in `site.json` for Chipyard/FireSim
availability; no `asp` study flow or harness launched FireSim, and it was removed with the
other early drivers (`hwtools.hls`, the `hwtools.xrt` sweeps,
`sim.run_regression`, `agentsparse.trace`). FPGA measurements run directly on the Alveo U280
through the XRT harness kernels (`asp deploy`).

### `T0–T4` tool-tier names

Early tool probes (`agentsparse-check`, `tools.check_all()`, both removed; `asp check`
probes every tool once) grouped host capabilities under coarse labels `T0` through
`T4`. Study contracts, records, and `asp` commands use explicit
named tiers instead (`model`, `est_fpga`, `sim_rtl`, `sim_c`, `cosim`, `synth_fpga`,
`route_fpga`, `sim_gate`, `synth_asic`, `route_asic`, `fpga`, `eval`, `projection`; see
`docs/contracts/results.md`), while the test runner (`scripts/run_tests.py`,
`docs/testing.md`) uses test-suite tiers `ci`, `merge`, `nightly`, and `card`.
