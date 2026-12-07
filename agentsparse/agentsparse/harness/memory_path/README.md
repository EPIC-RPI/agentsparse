# Memory-path harness

A stand-in landing spot for a unit on a memory read path (`docs/contracts/harness.md`,
*Memory-path harness*): the unit decides what to fetch and transforms what returns; the
harness supplies the memory (AXI4 on one Alveo U280 HBM pseudo-channel, or its calibrated
simulation model), the consumer, a pass-through **baseline** (`mp_passthrough`) in the same
wrapper, and hardware counters that turn each run into transferable coefficients.

Silicon calibration sweeps, preset fits, and routed resource breakdowns live in
[`CALIBRATION.md`](CALIBRATION.md); clean-room infrastructure origins live in
[`PROVENANCE.md`](PROVENANCE.md).

## Quick start

```bash
asp new my_gather --flavor rtl --harness memory-path
asp -C my_gather harness init                           # starter unit, golden model, tb, points
asp -C my_gather harness sim                            # unit + baseline vs hbm_u280_banks2
asp -C my_gather results vs-baseline --metric port_efficiency
asp -C my_gather deploy build                           # ~1 min package + ~1.5–2 h link (gate)
asp -C my_gather deploy status
asp -C my_gather deploy run --lock <lockfile>           # same points on the U280 card (gate)
```

`asp harness init` writes `hw/rtl/<unit>.sv` (a copy of `mp_passthrough`),
`hw/rtl/gen/mp_params.svh`, `model/<unit>.py` (`run` and `job`), `model/test_<unit>.py`,
`tb/<unit>/test_<unit>.py`, `harness_points.json`, and a walkthrough section, setting
`[harness] name = "memory-path"`, `baseline = "mp_passthrough"`, and `unit = "<unit>"`. Edit
`model/<unit>.py` first, then `hw/rtl/<unit>.sv` (listing submodules under `[harness]
sources`), then `harness_points.json`. Built-in reference units in `example/`:
`mp_passthrough`, `mp_index_gather`, `mp_zip2` (multi-stream), and `mp_dup` (expanding).

## Interface & parameters

| Signal group | Notes |
|---|---|
| `clk`, `rst_n` | Synchronous active-low reset, released 2 cycles after kernel reset |
| `start`, `done` | Single-cycle pulses; `cfg_*` stable from `start` to `done`; `done` after final output beat handshake |
| `cfg_base [ADDR_W]` | 64-bit byte address, **4 KiB page-aligned** |
| `cfg_len [LEN_W]`, `cfg_user [CFG_W]` | 32 bits each, unit-defined |
| `tbl_addr [TBL_AW] -> tbl_data [TBL_DW]` | Host-written 4096 × 32-bit side table, synchronous 1-cycle read |
| `req_valid/ready`, `req_addr`, `req_beats [BEATS_W]`, `req_tag [TAG_W]` | Beat-aligned, `1..MAX_BURST` beats; **must never cross a 4 KiB page** |
| `rsp_valid/ready`, `rsp_data [BEAT_W]`, `rsp_tag`, `rsp_last` | In request order per `req_tag`; distinct tags may interleave beat by beat |
| `out_valid/ready`, `out_data [OUT_W]`, `out_last` | `OUT_W = OUT_BEATS * BEAT_W`; `out_last` marks the job's final output beat |

Units include `mp_params.svh`, use `MP_*` macros for widths, and declare no SV parameters.
Key harness parameters (`model/config.py`, overridable via `--set`): `BEAT_W` (`256` default,
calibrated on U280; `512` uncalibrated), `OUT_BEATS` (`1`, `2`, or `4`), `MAX_BURST` (`16` at
256-bit), `TAG_W` (`2` default, `1..4`), `MAX_OUTSTANDING` (`32`, above the U280 port's `17`).

## Counters, coefficients & presets

Wrapper counters (`rtl/mp_counters.sv`, cleared on `start`, frozen on `done`): `busy_cycles`,
`requests`, `beats_requested`, `beats_delivered`, `req_stall_cycles`, `rsp_stall_cycles`,
`out_beats`, `out_stall_cycles`, `occ_sum`, `occ_max`, and an order-sensitive output checksum.
Derived metrics (`model/job.py`): `port_efficiency` (`beats_delivered / busy_cycles`),
`beats_per_request`, `requests`, `gbps`, `time_us`, `occ_mean` (`occ_sum / requests` is mean
outstanding latency by Little's law), and `out_efficiency`.

Every `sim_rtl` and `model` record stamps its memory preset in `params.memory`
(`docs/contracts/results.md`, *Conventions*), so candidates pair only with baselines on the
same preset:

| Preset (`--memory` / `ASP_MP_MEMORY`) | What it models | Pricing profile (`model` tier) | Held-out mean `\|sim / card - 1\|` (`n = 114`) |
|---|---|---|---|
| `hbm_u280_banks2` *(default)* | 17-burst port (86-cycle RT + jitter) + 16 × 1 KiB banks, 24-cycle row-hit saving, and burst-length bank busy (`11.3 + 2/3 * beats`, floor `16`) | `axi3_hbm_pc_256_banks2` | **0.043** |
| `hbm_u280_banks` | Same 16-bank + row-hit model with fixed 16-cycle bank cycle | `axi3_hbm_pc_256_banks` | 0.047 |
| `hbm_u280` | Port round trip and 17-burst cap only (no banks; up to 2.9× optimistic on 16 KiB bank strides) | `axi3_hbm_pc_256` | 0.191 |

## Consumer modes, output width & custom baselines

- **Consumer modes:** `sink` (`out_ready = 1`, correctness via checksum and counters —
  **always measure speed in `sink` mode**; on the card a sink or throttled `bit_exact` is
  checksum-equal only, blind to lanes swapped inside a beat: `model/checksum.py`; the
  simulation also compares every output beat), `drain` (writes output back to HBM for
  byte-for-byte host verification, sharing the port and running 1.24–1.59× slower on the
  card), and `throttled` (32-bit rotating `out_ready` mask, default `0xAAAAAAAA`).
- **Wider consumers (`OUT_BEATS`):** A unit that expands data or merges streams (`>1` output
  beat per read beat) is capped at `1/N` of the port by `OUT_BEATS = 1`. Pass `--set
  OUT_BEATS=2` (or `4`) in `asp harness sim` and `asp deploy build` (`OUT_BEATS` is part of
  the generated bitstream).
- **Custom baselines (`[harness] baseline_job`):** When a unit changes data volume (compresses
  or expands), set `baseline_job = "model/base.py::baseline"` in `study.toml` returning the
  `mp_passthrough` job that delivers **the same information**, and compare `time_us` or
  `cycles` rather than `port_efficiency`.

## Multi-stream rules (measured on U280, `CALIBRATION.md`)

1. **Credit-gate per-tag FIFOs (deadlock rule):** When issuing concurrent streams across tags
   (`mp_zip2`), issue a request on tag `t` only when `in_flight[t] + fifo_count[t] + req_beats
   <= FIFO_DEPTH` so `rsp_ready` never drops and one stalled tag cannot block another.
2. **Bank placement rule:** Concurrent stream regions separated by an exact multiple of
   **16 KiB** walk the same HBM banks in lockstep and lose 1–14 % on the card (unmodelled in
   simulation; `asp harness sim` prints a warning). Offset each stream's base address by at
   least one 4 KiB page modulo 16 KiB, or issue ≥2 consecutive 16-beat bursts (1 KiB) per
   stream turn.
3. **Credit-sizing rule:** Loaded HBM round trip rises from ~85 cycles to ~120 cycles (2
   streams) and ~150 cycles (4 streams). Size total gather credits for **~190–200 cycles** at
   port rate: **≥96 beats/stream for 2 streams**, **48–64 beats/stream for 4 streams**.

## Card commands & encoded pitfalls

- `asp deploy build` packages `.xo` (verifying descriptor, clock associations, and `sp=` HBM
  bank binding) and launches a detached `v++` link (**88–90 min measured; plan for 2 h**).
- Serialize card runs with `asp deploy run --lock <lockfile>` (after `source
  /opt/xilinx/xrt/setup.sh`; see `docs/getting-started.md`). `asp deploy cost --build-dir B`
  extracts per-unit LUT/FF/BRAM/URAM from the kept routed checkpoint (~3–10 min).
- **Pitfalls:** Short requests hurt (`<= 17 * beats_per_request / 86` beats/cycle); jobs
  shorter than ~20 round trips measure ramp-up (`steady_state` warns); jobs exceeding ~400 k
  cycles are card-only (~20 k cyc/s Python memory model); avoid unpacked `'{default: '0}`
  patterns in shared RTL because older Yosys ASAP7 builds (`yosys_asic` 0.65 vs `asparse-hw`
  0.68) reject them (`tests/test_harness_yosys.py`).

## Known limits

Single HBM pseudo-channel per unit instance; `OUT_BEATS` in `{1, 2, 4}` (partial final beat
zero-padded); 4096-word side table (~5–6 ms AXI-Lite load); 32-cycle throttle period; Python
simulation ~20 k cycles/s; multi-stream same-bank collisions warned rather than simulated.
