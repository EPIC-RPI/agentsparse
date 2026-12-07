# Provenance of the memory-path harness

Some generic plumbing in this harness was adapted from an earlier unpublished U280
fetch unit by the same research group. This note records every file that was adapted, what
was kept, what was removed, and every file written from scratch in this repository so any
reviewer can audit the boundary. Only generic infrastructure crossed (bus adapters, FIFOs,
register blocks, counters, host plumbing, build scripts). Nothing specific to the earlier
unit — its datapath, address layout, descriptor or table formats, state machines, register
map, or measurements — appears anywhere in this repository.

Files in the "Adapted from" column use `<unit>_krnl.sv` and `<unit>_host.py` where the
earlier repository named its unit. Every hardware module here was rewritten from scratch to
`docs/contracts/hardware-style.md` (declarative `_q`/`_d` style, checkable headers, one
golden function and cocotb testbench per module); no RTL lines were copied verbatim.

## 1. Generic plumbing adapted and rewritten

| Here | Adapted from | Generic concept kept | Removed / rewritten |
|---|---|---|---|
| `lib/rtl/asp_fifo.sv` | `flavors/rtl/rtl/sync_fifo.sv` | First-word-fall-through FIFO with registered count | Rewritten to `hardware-style.md`; unit-specific macros and widths dropped |
| `memory_path/rtl/mp_rd_adapter.sv` | `flavors/rtl/rtl/axi_rd_master.sv` | Credit-gated AR issue (credits held from issue to last beat) and AXI occupancy (`ar_fire` to `r_last`) | Unit ID scheme and burst field width removed; R channel buffered via `asp_fifo`; `harness.md` `req_*`/`rsp_*` ports |
| `memory_path/rtl/mp_drain.sv` | `flavors/rtl/rtl/out_drain.sv` | Drain-to-HBM verification path with `idle` waiting for all `B` acknowledgements | Unit's fixed row burst removed; streams arbitrary lengths in max-length bursts |
| `memory_path/rtl/mp_counters.sv` | `flavors/rtl/rtl/perf_mon.sv` | Run-scoped 64-bit counters cleared on `start` and frozen on completion | All unit-specific stall/row counters removed; implements the 10 generic counters of `harness.md` (with registered inputs for ASAP7 timing) |
| `memory_path/rtl/mp_csr.sv` | `flavors/rtl/rtl/csr_regs.sv` | Single-outstanding AXI-Lite slave, `START` pulse, auto-incrementing side-table write port, LO/HI 64-bit counter reads | Entire unit register map, magic word, table banking, and entry packing replaced |
| `memory_path/rtl/mp_control.sv`, `memory_path/kernel.py` | `flavors/rtl/rtl/<unit>_krnl.sv` | Vitis `user_managed` RTL kernel pattern (`ap_clk`/`ap_rst_n`, 2-FF reset sync, elaboration-checked top widths) | Unit logic and idle-streak heuristic removed; explicit unit `done` + `drain_idle` + `csum_idle` end the job |
| `memory_path/fpga/build.py` (`kernel_xml`) | `vitis/kernel.xml` | `hwControlProtocol="user_managed"` and synthetic `gmem` pointer offset `0x800` for HBM bank binding | Generated per kernel name and beat width |
| `memory_path/fpga/package_kernel.tcl` | `vitis/package_kernel.tcl` | `ipx::package_project` / `package_xo` flow, explicit bus-to-clock associations, `0x1000` `reg0` block | Parameterised via `-tclargs` for arbitrary tops, source lists, and include directories |
| `memory_path/fpga/build.py` (`link_cfg`, `link_script`, `check_xo`) | `vitis/link.cfg`, `vitis/build.sh` | `sp=<cu>.gmem:HBM[n]`, link thread cap, `.xo` zip check before `v++ --link`, `source` before `set -u` | Machine paths read from `site.json`; `--save-temps` and detached `setsid` link with `link_exit.txt` added |
| `memory_path/host/xrt_shim.py` | `host/xrt_shim.py` | Pure `ctypes` wrapper around `$XILINX_XRT/python/xrt_binding.py` (five signature fixes, canonical xclbin UUID offset, non-shared CU context) | Originally written in an earlier Apache-2.0 open project by Garrett Gagnon; unused helpers trimmed |
| `memory_path/host/run_point.py`, `host/protocol.py` | `host/<unit>_host.py` | `MAGIC`/`GEOMETRY` check, bank query, register programming, busy-poll `STATUS`, counter/checksum/drain check, one process per point (`RESULT {json}`) | All unit data packing, descriptors, and expected-value functions removed; driven by generic `Job` objects |
| `memory_path/sim/env.py` (`AxiMemory`) | `flavors/rtl/tb/common/axi_mem_model.py` | Cocotb `begin_cycle` / `ReadOnly` / `end_cycle` driver around `AxiReadMemory` + in-order write channel | Write-response `b_offered` cycle accounting bug fixed |
| `memory_path/README.md` (pitfalls) | `docs/decisions.md` | Platform lessons (port-level request pricing, HBM bank binding, `.xo` packaging) | All unit-specific text and measurements omitted |

## 2. Written from scratch in this repository (nothing adapted)

- **Shared library & first memory-path modules:** `lib/rtl/asp_ram_sdp.sv`,
  `lib/rtl/asp_width.sv`, `memory_path/rtl/mp_checksum.sv`, `mp_consumer.sv`,
  `mp_datapath.sv`, `mp_unit_select.sv`, `mp_passthrough.sv`, `mp_index_gather.sv`, and
  `mp_index_prefetch.sv`, together with all of their Python golden models (`model/*.py`) and
  per-module cocotb testbenches (`tb/*/`).
- **Multi-stream, wide-consumer, cost & slice extensions:** `memory_path/rtl/mp_zip2.sv`,
  `mp_zip_issue.sv`, `mp_dup.sv`, `model/tag_policy.py`, `model/estimate.py`,
  `sim/memory.py`, `fpga/cost.py` (`fpga/kernel_util.tcl`), `example/`, and `slices/`.
- **Calibration constants:** Base port constants (`17` outstanding bursts, `86`-cycle round
  trip) were already in `hwtools/sim.py` and `estimators/hbm_pricing.py` before this harness
  (earlier unpublished in-house measurements on this card).
  All bank-aware presets (`hbm_u280_banks`, `hbm_u280_banks2`, `axi3_hbm_pc_256_banks`,
  `axi3_hbm_pc_256_banks2`) were fitted exclusively on open U280 sweeps of `mp_passthrough`,
  `mp_index_gather`, and `mp_zip2` (`CALIBRATION.md`).
- **Reuse in sibling harnesses:** `harness/stream/host/run_point.py` and `runtime/card.py`
  import `memory_path/host/xrt_shim.py`; `harness/stream/` and `harness/operator/` adapt the
  same parameterised `package_kernel.tcl` and detached `v++` build flow.
