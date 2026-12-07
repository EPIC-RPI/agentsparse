# Tool wrapper return shapes (`agentsparse.hwtools`)

*(For study evidence records in `results/records.jsonl`, see
[`docs/contracts/results.md`](contracts/results.md). This page documents the internal Python
dictionaries returned by `agentsparse.hwtools` and `agentsparse.estimate`; where each tool
is started is [`docs/tools.md`](tools.md).)*

Every `agentsparse.hwtools` entry point returns one JSON-serializable dictionary so callers
never scrape raw tool logs:

- `ok` (`bool`) is always present. When `False`, `error` (`str`) states why, and when a
  subprocess ran, `log_tail` carries its last 40 lines and `returncode` its exit status.
- Numbers are **measured** unless marked otherwise: `estimated: true` marks open synthesis or
  analytical estimates (`yosys_xilinx`, `estimate.*`); `pre_layout: true` marks pre-layout
  ASAP7 numbers with zero wire parasitics (`synth_asic`). Out-of-context Vivado numbers are
  optimistic by roughly 10–30 % relative to a full shell-integrated chip.
- Provenance: a `tools` block (tool → version string) or `<tool>_version` field, plus the
  FPGA `part` or ASIC PDK.
- Scratch reports and logs stay inside `workdir` (never the study root).

## `sim.run_testbench(tb_dir)`

| Key | Type | Meaning |
|---|---|---|
| `ok` | `bool` | All cocotb tests passed **and** `make` exited `0` (verdict read from `results.xml`, never exit code alone) |
| `tests`, `passed`, `failed` | `int` | Test counts from `results.xml` |
| `failures` | `list[{test, message}]` | First 500 chars of each failure message |
| `duration_s` | `float` | Wall-clock time |
| `tools` | `{verilator, cocotb-config}` | Tool versions |
| `tb_dir` / `returncode` / `log_tail` | — | Subprocess diagnostics |

## `sim.AxiReadMemory(mem, ...)` / `.hbm_u280(mem)`

Cycle-stepped AXI read slave driven by the harness cocotb environments
(`agentsparse/harness/memory_path/sim/env.py` and `harness/operator/tb/common.py`): per-ID
in-order queues, latency + jitter, outstanding-burst cap, AR-ready / R-offer stalls, cross-ID
interleave, and alignment / burst / 4 KiB page checks. `stats()` returns:

| Key | Meaning |
|---|---|
| `beats`, `requests`, `beats_per_request`, `cycles` | Issued and returned AXI read traffic |
| `window_efficiency` | Beats per cycle over the first-to-last R-beat window |
| `occ_max`, `occ_mean` | Bus occupancy (outstanding bursts) |
| `settings`, `calibration` | Model parameters and U280 run-length calibration anchors |

## `synth.yosys_stats(sources, top)`

Returns `num_cells`, `num_wires`, `num_memories`, `cell_counts` (generic Yosys cell type →
count), and `tools.yosys`. Relative logic complexity only, not physical area.

## `synth.yosys_xilinx(sources, top, family="xcup")`

| Key | Meaning |
|---|---|
| `estimated: true`, `calibration` | Always estimated (`est_fpga`): FF within 1–2 % of Vivado; LUT error is design-dependent and of either sign (+25–45 % on control-heavy logic, −46 % on multiplier-heavy datapaths) |
| `utilization.{lut, ff, carry, dsp, bram_tiles, uram, lut_as_memory}` | Counts from Yosys `synth_xilinx` (`bram_tiles`: RAMB36 tiles, a RAMB18 counted as half) |
| `cell_counts`, `family`, `tools.yosys` | Cell breakdown and tool version |

## `synth.vivado_ooc(sources, top, clk_port, clk_mhz, impl=False)`

| Key | Meaning |
|---|---|
| `part`, `vivado_version`, `clk_mhz`, `period_ns`, `workdir`, `wall_seconds` | Run metadata (`synth_fpga` / `route_fpga`) |
| `synth.wns_ns`, `tns_ns`, `failing_endpoints`, `total_endpoints`, `whs_ns`, `ths_ns` | Post-synthesis timing at target clock |
| `synth.utilization.{lut, ff, carry8, lut_as_logic, lut_as_memory, bram_tiles, uram, dsp, available{…}}` | Resource counts and device totals |
| `synth.critical_path.{slack_ns, met, source, destination, data_path_ns, logic_ns, route_ns, logic_levels, logic_cells}` | Worst path from `report_timing` |
| `synth.seconds` | `synth_design` wall time |
| `impl` | Post-route timing and utilization plus `route_ok`, `routing_errors`, `fully_routed_nets`, `dynamic_power_w`; `null` when `impl=False` |
| `timing_met` | `WNS >= 0` at the verdict stage (and routed when `impl=True`) |
| `warnings.{total, filtered_benign, top[{message, count}]}` | Filtered OOC warning summary (`HD.CLK_SRC`, `HD.PARTPIN_LOCS` suppressed) |

`synth.vivado_fmax(...)` wraps `vivado_ooc` in a binary search (`fmax_mhz`, `bracket_mhz`,
`bracketed`, `runs[]`, `best`).

## `synth.asap7_sta(sources, top, clk_port, clk_mhz, corner=None)`

*(Standalone pre-layout helper; the full study ASIC flow including ORFS place-and-route and
FakeRAM macros is `agentsparse.asic` / `asp asic`, documented in [`docs/asic.md`](asic.md).)*

| Key | Meaning |
|---|---|
| `pre_layout: true`, `pdk` | Yosys + ABC liberty mapping + OpenSTA (`synth_asic`, always `estimated: true`) |
| `corner`, `liberty` | The one corner that mapped, gave the area and timed (`tt`, `ss`, `ff`; default `asic.platform.DEFAULT_CORNER`), and its libraries (`synth.asap7_libraries`): `files`, `sta` (the per-category liberties, corrected copies where `asic.platform.corrected_libs` fixes areas), `map` (their merge with the platform's dont-use cells marked, built under `lib_dir`), `voltage_v`, `temperature_c`, `corrected`, `dont_use` |
| `area_um2`, `cells` | Cell count and area from `stat -liberty` |
| `worst_slack_ps`, `tns_ps`, `critical_path_ps`, `startpoint`, `endpoint`, `period_ps` | Timing in picoseconds |
| `timing_met`, `seconds.{yosys, sta}`, `tools.{yosys, sta}`, `workdir` | Run summary (ABC on a ~70k-LUT-class netlist takes ~15–35 min) |

## `estimate("hbm_pricing", phases=[...], profile=..., fixed_cycles=0)`

| Key | Meaning |
|---|---|
| `estimated: true`, `model`, `params`, `profile`, `source` | Calibrated HBM request-pricing profile (`axi3_hbm_pc_256`, `axi3_hbm_pc_256_banks`, `axi3_hbm_pc_256_banks2`, or `vitis_maxi_512`) |
| `phases[].cycles`, `phases[].ports[].{beats, requests, cycles, binding, port_efficiency, in_flight}` | Per-phase and per-port cycles and binding bound (`port`, `occupancy`, or `request_cost`) |
| `cycles`, `us`, `fixed_cycles`, `bytes_by_port`, `gbps_by_port`, `port_ceiling_gbps` | Totals and port bandwidths |

## `launch.run(tool, args, timeout=...)`

The one way a tool is started (`docs/tools.md`): a `launch.Run` with `tool`, `cmd`,
`returncode` (None when it did not run to an exit), `stdout`, `stderr`, `seconds`, `log`,
`missing` (the tool is not on this host: a gap, exit code 3), `timed_out`, `error` (could
not be started); `ok` is exit 0, `why()` one line saying why not, `tail(n)` the output's last
lines.

## `xrt.parse_result_line(output)`

`(result, None)` with the JSON object of the last `RESULT {json}` line a card host program
printed, or `(None, why)`.

## `estimate.estimate(name, **params)`

Registry dispatcher returning `model`, `params`, `estimated: true`, and the estimator's
outputs.
