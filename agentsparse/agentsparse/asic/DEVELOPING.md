# Developing `agentsparse.asic` (`asp asic`)

Developer notes, implementation mechanics, calibration measurements, and encoded tool
pitfalls for `agentsparse/asic/`. Study user and reviewer documentation lives in
[`docs/asic.md`](../../docs/asic.md).

## 1. Module & flow architecture

- **`platform.py`:** Locates `orfs_root`, `tools.openroad`, `tools.yosys_asic` (falling back
  to `tools.yosys`), `tools.sta`, and `fakeram_root` (`<orfs_root>/../tools/FakeRAM2.0` when
  unset) from `site.json`. Validates every corner's `.lib` cell areas against the ASAP7 LEF
  (`corrected_libs`), writing scratch copies into the build directory whenever a cell has area
  `<= 0` or differs from its LEF footprint by `> 2×` (fixing upstream
  `asap7sc7p5t_INVBUF_RVT_TT_nldm_201020.lib`, where `INV`/`BUF`/`HB` cells carried 16× LEF
  area and `CKINVDC` carried `0`, inflating TT pre-layout area ~1.7× via 400+ `CKINVDC` cells).
- **`design.py` & `run.py`:** Resolves study parameters (`flow.params` into
  `build/<point>/gen/`), handles `--role baseline` against `study.toml [baseline] params`
  (building the baseline configuration while stamping candidate `params` for `vs_baseline`),
  hashes all inputs (`inputs.sha256`) so ORFS `make` resumes cleanly only when sources,
  included headers, macros, and settings match, and orchestrates utilization/hold retries.
- **`memory.py` & `orfs.py`:** Elaborates `asp_ram_sdp` shapes, invokes FakeRAM2.0, slices
  widths `> 128` bits, packs macros on track-aligned core edges, and runs the register-stub
  fallback (`--force-macro-failure` exercises the end-to-end fallback in
  `tests/test_asic_power.py::test_fallback_end_to_end`).
- **`activity.py` & `gatesim.py`:** Parses VCD/SAIF dumps directly (the workstation OpenROAD
  binary lacks `read_vcd`/`read_saif`), emits OpenSTA pin-activity Tcl, and builds Verilator
  zero-delay gate simulations from `6_final.v` + Yosys-converted Liberty cell models.
- **`explain.py` & `compare.py`:** Recovers RTL source operators along critical register-pair
  cones (`asp asic explain`) and diagnoses unpaired power records (`asp asic pairs`).

## 2. FakeRAM2.0 geometry, floorplanning & the PDN experiment

- **Aspect ratio & pin pitch:** FakeRAM2.0 places all signal pins on the left edge. Its
  default bank/mux choice turns a `4096`-word RAM into a `4 × 1300 µm` sliver, and packing `< 3`
  M4 tracks per pin left 30 detailed-route DRCs on a `64 × 32` macro (`11.2 µm` tall vs `0`
  DRCs at `21 µm`). `memory.py` searches `(banks, col_mux)` for minimum area subject to `>= 3`
  M4 tracks/pin and penalises aspect ratios beyond `4:1`.
- **Bounding-box growth (`memory.fit_pins`):** On shapes such as `4096 × 128`, FakeRAM2.0
  emits top pins beyond its declared LEF `SIZE` (`177.2 µm` vs `166.6 µm`), causing `GRT-0039`
  out-of-die errors; `fit_pins` expands LEF `SIZE` and obstructions to enclose all pins.
- **Two-column edge packing & routing capacity (`orfs.pack_macros`):** Places macros in right
  (`R0`) and left (mirrored) columns with all pin edges facing the standard-cell core, a
  `5 µm` vertical halo (`MACRO_HALO_UM`; `2 µm` left 8 pin DRCs), and `70 %` FastRoute layer
  capacity (`tcl/fastroute_macros.tcl`; ORFS's `50 %` overflowed at macro pin edges).
- **Why macro PDN strapping (`PDN-0018`) is not enabled:** Supplying a custom `PDN_CFG` with
  `pdngen::specify_grid macro` (M5 straps + M4→M5→M6 connections) failed in `pdngen` with
  `PDN-0002` (*"No shapes on layer M4_PIN_hor / M4_PIN_ver"*) despite M4 VDD/VSS rails in the
  FakeRAM LEF, and left routed area, timing, and power unchanged. Documented as a known limit.

## 3. Hold-repair & utilization retry loops

1. **Placement / routing congestion retries:** Default core utilization is `40 %` (`PLACE_DENSITY
   = util + 0.20`). If global placement (`GPL-0305` IO-less seed divergence is retried with
   initial-placement-only flag), global route, or detailed route fails, `run.py` scales
   utilization by `0.75×` up to twice.
2. **Post-route hold repair without incremental DRT:** Because this OpenROAD build cannot
   legalize buffers post-route, CTS repairs hold with `HOLD_SLACK_MARGIN = 10 ps`. If post-route
   `whs_ps < 0` persists, `run.py` re-implements up to twice: disabling hold checks at FakeRAM
   macro inputs when a macro's placeholder `50 ps` hold spec is the culprit (stamped in `note`),
   otherwise raising the CTS hold margin by `|whs_ps| + 10 ps`.

## 4. Measured activity-source calibration (ASAP7 TT, 300 MHz post-route)

| Unit & workload | `default-activity` | `rtl:` (`coverage`) | `gate:` (routed netlist) |
|---|---:|---:|---:|
| `topk_matvec` (`K = 704`, unit testbench, 175,984 cyc) | 5.21 mW | 6.21 mW (`1.00`) | **5.10 mW** |
| `replay_datapath`, `mul_exact` (layer-10 capture, 37,939 cyc) | 5.86 mW | 3.55 mW (`1.00`) | **1.75 mW** |
| `replay_datapath`, `mul_or_sm` `K = 6` (same capture) | 2.39 mW (`0.41×`) | 3.01 mW (`0.85×`) | **1.50 mW (`0.86×`)** |

Vectorless `default-activity` exaggerates approximate-multiplier power savings (`0.41×` vs
`0.86×` on real activations), and OpenSTA combinational propagation from register outputs
(`rtl:`) still overstates datapath toggling by ~2× relative to gate-level netlist simulation
(`gate:`).

## 5. Additional encoded OpenSTA, ORFS & Verilator pitfalls

- **ORFS corner default:** ASAP7 ORFS defaults to `FF` when `CORNER` is omitted; `platform.py`
  passes `CORNER=TC|WC|BC` explicitly on every invocation, and `synth_asic` runs ORFS's own
  corner-specific synthesis rather than `hwtools.synth.asap7_sta`. That helper (the replay
  harness's pre-layout step) maps, takes area and times at one corner too, default
  `DEFAULT_CORNER`, from the libraries `platform.corrected_libs` gives, merged as ORFS
  merges them; it no longer reads the site's `asap7_merged_lib` (an FF merge).
- **No KLayout required:** `orfs.run` targets `6_report.log`, producing final `.v`, `.def`,
  and `.spef` without GDS merge.
- **OpenSTA `set_power_activity`:** In this OpenSTA build, `set_power_activity -pins` silently
  ignores driver (output) pins and rejects pin-object lists; `activity.TCL_PROC` invokes
  `sta::set_power_pin_activity` per resolved pin object (`tcl/synth_named.tcl` preserves
  `*_q_reg` names across synthesis).
- **Verilator unpacked-array tracing:** Verilator omits unpacked arrays `> 32` elements by
  default (dropping 129-bin histograms and register files from `rtl:` coverage);
  `activity.TRACE_ARGS` passes `--trace-max-array 65536 --trace-max-width 65536` and forces a
  rebuild if cached flags differ.
