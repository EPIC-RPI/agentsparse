# Landing spots

> **Optional — after your first study.** Every landing spot below except `u280_hbm_port` is
> provisional (its coefficients carry unknown or literature-inferred ranges). Skip projections
> in a first study unless your brief explicitly asks a transfer question; see
> [`docs/project.md`](../project.md).

One page per spot, generated from `agentsparse/project/spots/<name>.toml` (do not edit the
pages; regenerate with `asp project spots --spot NAME --markdown`). Format, pricing form and
records: [`docs/project.md`](../project.md). Sources: the four curated research profiles in
[`profiles/`](profiles/) (`public` literature and vendor specifications only; nothing in them
was measured on local hardware except the U280 figures marked `[M]`).

| Spot | Status | Scope priced | Built from |
|---|---|---|---|
| [`u280_hbm_port`](u280_hbm_port.md) | **reference** (measured) | one HBM2 pseudo-channel port at 300 MHz, the harness itself | `hbm_pricing` profile `axi3_hbm_pc_256` + [`memory_controller.md`](profiles/memory_controller.md) |
| [`hbm2_controller_u280`](hbm2_controller_u280.md) | provisional | one HBM2 pseudo-channel, unit inside the hard controller at 450 MHz | [`memory_controller.md`](profiles/memory_controller.md) |
| [`hbm3_controller`](hbm3_controller.md) | provisional | one HBM3 pseudo-channel | [`memory_controller.md`](profiles/memory_controller.md) |
| [`ddr5_controller`](ddr5_controller.md) | provisional | one DDR5 32-bit subchannel | [`memory_controller.md`](profiles/memory_controller.md) |
| [`nvidia_tma_h100`](nvidia_tma_h100.md) | provisional | one SM's TMA with its 1/132 share of H100 SXM HBM3 | [`nvidia_tma.md`](profiles/nvidia_tma.md) |
| [`intel_dsa_v1`](intel_dsa_v1.md) | provisional | one DSA 1.0 device, one job = one batch | [`intel_dsa.md`](profiles/intel_dsa.md) |
| [`cxl_type3_expander`](cxl_type3_expander.md) | provisional | one CXL type-3 expander and its host link | [`near_data_nodes.md`](profiles/near_data_nodes.md) |

## Demonstration: topk-matvec's down_proj traffic through every spot

**This demonstrates the mechanism; it is not a claim about the unit or about any of these
places.** Run on a scratch clone of the topk-matvec study (a top-k column-select
matrix-vector unit, at an earlier commit; never on the study itself; the study is not
included here, its unit is: `agentsparse/harness/operator/units/topk_matvec/`), consuming its
model-tier behaviour records (one input vector of TinyLlama layer 10 `down_proj`: 2048-byte
int8 columns, column-major, 4 x 16-beat requests per column, and the selector's measured
`preamble_cycles`; dense baseline = every column). Commands:

```
asp project request_pricing --tier model --set fixed_from=preamble_cycles \
    --set op_bytes=2048 --set base_op_bytes=11534336 --spot <spot>      # each spot
asp project end_to_end_share --tier projection --set share=0.2619 \
    --label "down_proj share of a decoder layer's weight bytes"
```

`op_bytes=2048` (one column per copy or descriptor) and `base_op_bytes=11534336` (the whole
column-major matrix is one contiguous run) are stated from the study's own layout note; they
matter only for the TMA and DSA spots. Times are microseconds per input vector; bands are the
coefficient ranges' extremes; "-" means the speedup is not quoted because its band contains 1.

| spot | status | K | baseline us (band) | candidate us (band) | speedup | band | verdict | top band contributors |
|---|---|---|---|---|---|---|---|---|
| u280_hbm_port | reference | 704 | 1226 | 172 | 7.11 | point | point (reference) | none (no ranges) |
| u280_hbm_port | reference | 1056 | 1226 | 249 | 4.92 | point | point (reference) | none (no ranges) |
| u280_hbm_port | reference | 1408 | 1226 | 326 | 3.76 | point | point (reference) | none (no ranges) |
| cxl_type3_expander | provisional | 704 | 503 (222 .. 918) | 67 (31 .. 123) | 7.52 | 6.25 .. 7.78 | faster | consumer_bandwidth, clock_mhz, job_offload |
| cxl_type3_expander | provisional | 1056 | 503 (222 .. 918) | 98 (45 .. 180) | 5.12 | 4.51 .. 5.24 | faster | consumer_bandwidth, clock_mhz, job_offload |
| cxl_type3_expander | provisional | 1408 | 503 (222 .. 918) | 130 (59 .. 237) | 3.88 | 3.52 .. 3.95 | faster | consumer_bandwidth, clock_mhz, job_offload |
| ddr5_controller | provisional | 704 | 701 (485 .. 4268) | 97 (65 .. 553) | 7.21 | 6.07 .. 7.93 | faster | clock_mhz, in_flight, latency |
| ddr5_controller | provisional | 1056 | 701 (485 .. 4268) | 141 (96 .. 819) | 4.97 | 4.40 .. 5.30 | faster | clock_mhz, in_flight, latency |
| ddr5_controller | provisional | 1408 | 701 (485 .. 4268) | 185 (126 .. 1086) | 3.79 | 3.45 .. 3.98 | faster | clock_mhz, in_flight, latency |
| hbm2_controller_u280 | provisional | 704 | 857 (857 .. 8050) | 120 (120 .. 1019) | 7.15 | 7.15 .. 7.90 | faster | in_flight, latency, residual |
| hbm2_controller_u280 | provisional | 1056 | 857 (857 .. 8050) | 174 (174 .. 1522) | 4.94 | 4.94 .. 5.29 | faster | in_flight, latency, residual |
| hbm2_controller_u280 | provisional | 1408 | 857 (857 .. 8050) | 227 (227 .. 2025) | 3.77 | 3.77 .. 3.97 | faster | in_flight, latency, residual |
| hbm3_controller | provisional | 704 | 1438 (471 .. 8853) | 187 (62 .. 1121) | 7.69 | 6.43 .. 7.97 | faster | latency, in_flight, clock_mhz |
| hbm3_controller | provisional | 1056 | 1438 (471 .. 8853) | 277 (92 .. 1674) | 5.19 | 4.59 .. 5.32 | faster | latency, in_flight, clock_mhz |
| hbm3_controller | provisional | 1408 | 1438 (471 .. 8853) | 367 (121 .. 2228) | 3.92 | 3.56 .. 3.99 | faster | latency, in_flight, clock_mhz |
| intel_dsa_v1 | provisional | 704 | 386 (372 .. 858) | 55 (50 .. 120) | 7.01 | 6.27 .. 7.74 | faster | clock_mhz, latency, job_round_trip |
| intel_dsa_v1 | provisional | 1056 | 386 (372 .. 858) | 79 (73 .. 174) | 4.88 | 4.51 .. 5.22 | faster | clock_mhz, latency, job_round_trip |
| intel_dsa_v1 | provisional | 1408 | 386 (372 .. 858) | 103 (96 .. 227) | 3.74 | 3.52 .. 3.93 | faster | clock_mhz, latency, job_round_trip |
| nvidia_tma_h100 | provisional | 704 | 498 (483 .. 3977) | 66 (63 .. 501) | 7.60 | 1.67 .. 7.95 | faster | ops_in_flight, in_flight, latency |
| nvidia_tma_h100 | provisional | 1056 | 498 (483 .. 3977) | 97 (93 .. 750) | 5.15 | 1.12 .. 5.31 | faster | ops_in_flight, in_flight, latency |
| nvidia_tma_h100 | provisional | 1408 | 498 (483 .. 3977) | 128 (124 .. 998) | - | 0.84 .. 3.99 | inconclusive | ops_in_flight, in_flight, latency |

The reference rows reproduce the study's own recorded `request_pricing` projections (7.11,
4.92, 3.76) and its end-to-end figures (1.290, 1.264, 1.238 at share 0.2619). Through the
decoder-layer share, every provisional band is narrow (for example 1.256 .. 1.269 at the CXL
spot, K = 1056) except the TMA's: 1.117 .. 1.297 at K = 704, 1.028 .. 1.270 at K = 1056, and
0.952 .. 1.244 (inconclusive) at K = 1408.

How to read it:

- **The ratio bands are narrow at the controller, DSA and CXL spots for a reason that is
  not reassuring.** Both sides read whole 2 KiB columns in 512 B bursts, so they meet the same
  bounds; the only terms that treat them differently are the selector's fixed cycles and,
  at the TMA and DSA, per-operation costs. What would really separate a scattered column read
  from a dense stream at a controller, row-buffer locality and bank conflicts, is **not
  modelled** (each controller spot's checklist says so). A narrow band here means "the
  coefficients we have do not distinguish the two sides", not "we know the answer".
- **The absolute times are very uncertain**: the baseline's band spans 2.3x at the DSA spot
  (372 .. 858 us) and up to 19x at the HBM3 controller (471 .. 8853 us), because the
  controllers' queue depth and fixed latency are unknown.
- **At the TMA the outcome depends on copies in flight.** The candidate's 1,056 2 KiB copies
  hide their ~170-cycle overhead only if several are outstanding per SM; nobody has
  published that number, and at the low end of its range (2) the advantage nearly vanishes
  (K = 1056) or reverses (K = 1408).
- **The CXL rows price the link on the bytes each side reads.** The consumer term is
  `out_bytes / consumer_bandwidth`, and topk-matvec's model records carry no `out_bytes`
  (nor `out_beats`), so both sides fall back to their bytes read, as the records' note says.
  The unit delivers far fewer bytes than it reads, so these rows are an upper bound on what
  crosses the link; state the output volume of both sides (`--set out_bytes=...
  base_out_bytes=...`) before quoting a CXL time or ratio. A pair where only one side has an
  output volume is refused.
- **`clock_mhz` leads at DDR5, DSA and CXL** only because the selector's ~5,760 fixed cycles
  are counted at the spot's clock. An ASAP7 run of the unit at that clock (in this lab)
  replaces an unknown with a measurement.

## What would narrow each band most

From each spot's top contributors (speedup band first, then the time band) and the profiles'
experiment lists. "Card" is the group's U280, "H100" the other server, "Xeon" a server with
DSA or CXL (the U280 host, an AMD Threadripper, has neither).

| Spot | Leading unknowns | Measurement that narrows it | Where |
|---|---|---|---|
| `u280_hbm_port` | none (measured) | writes (drain mode) and multi-stream bank conflicts are outside it | card |
| `hbm2_controller_u280` | `in_flight` (which queue a controller-side unit meets: 12, 64 or 76), `latency` | not reachable below the port on the card; a Shuhai-style pointer chase with the switch off bounds the latency; a Ramulator-style backend (memory_controller.md §7 proposal) for the queue | card + simulation |
| `hbm3_controller` | `latency` (controller fixed latency), `in_flight`, `clock_mhz` | vendor data only (memory_controller.md §8 q4-q5); Ramulator replay of the unit's address trace for the DRAM part; ASAP7 at the clock | simulation, ASAP7 |
| `ddr5_controller` | `clock_mhz`, `in_flight`, `latency` | ASAP7 run of the unit at the controller clock; vendor queue/latency data | ASAP7 |
| `nvidia_tma_h100` | `ops_in_flight`, `in_flight` (lines per SM), loaded `latency` | E3 (outstanding copies swept on all 132 SMs, HBM-resident) and E6(e) (pipeline depth), then E1 (latency vs copy size) — nvidia_tma.md §8 | H100 |
| `intel_dsa_v1` | `clock_mhz` (unobservable), `latency`, `job_round_trip` | state the unit's ASAP7 fmax instead of the engine clock; dsa-perf-micros read-buffer sweep and sync batch-1 size sweep (intel_dsa.md §8 experiment 1) | ASAP7, Xeon with DSA |
| `cxl_type3_expander` | `consumer_bandwidth` (link as achieved), `clock_mhz`, `job_offload` | MLC bandwidth and latency to a CXL node (near_data_nodes.md §8 E2); ASAP7 at 2 GHz (E3); offload cost needs a CXL device | Xeon with CXL, ASAP7 |
