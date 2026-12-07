# Landing spot `nvidia_tma_h100`: A unit in the copy path of one H100 SM's TMA (request side and fill side)

**PROVISIONAL**. Generated from `agentsparse/project/spots/nvidia_tma_h100.toml` by `asp project spots --spot nvidia_tma_h100 --markdown`; edit the TOML, not this page.

The per-SM bulk copy engine of Hopper, between global memory (through L2, from HBM3) and
shared memory. The unit is placed at insertion points A+B of the profile: it decides what is
fetched and transforms what lands in SMEM. The TMA has no arithmetic on the load path and no
extension interface, so any such unit is a proposal for new hardware. Priced per SM, with the
SM's 1/132 share of HBM bandwidth (the job split evenly over 132 SMs takes the same time if
each SM pays its fixed costs in parallel). The engine's queue depth, request rate and
per-operation issue cost are unknown and carried as ranges around simulator surrogates.

- **Placement:** Insertion points A (request side, setup -> request generator) and B (fill side, L2 response -> SMEM write) of nvidia_tma.md §5.
- **Scope priced:** one SM's TMA with its 1/132 share of H100 SXM HBM3 bandwidth, HBM-resident data
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/nvidia_tma.md`
- **Request size:** `request_bytes` is an upper limit (`max`): a shorter request moves only its own bytes
- **Ordering:** No ordering within an operation or between operations [D]; completion is per operation when the mbarrier's byte count reaches the declared total (nvidia_tma.md §3, §5).
- **Backpressure:** Responses are written at the destination SM and the barrier is updated without the TMAU [D patent]: a fill-side unit must reserve before requesting, never refuse a response (the harness's credit rule; nvidia_tma.md §5 B, §6).

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 1830 | 1600 .. 1980 | MHz | measured | nvidia_tma.md §6 Clock row (SM clock ~1.6-1.98 GHz; CONC §3: 1,830 MHz locked, 1.98 GHz native [D measured]) | the profile's ~1.6-1.98 GHz span; nominal the locked clock CONC measured at | ASAP7 run of the unit at a 0.5 ns clock; nvidia-smi clocks.sm on the H100 |
| `request_bytes` | 128 | - | bytes | documented | nvidia_tma.md §3 and §7 (requests are at most one L2 cache line, 128 B in four 32 B sectors; PAT1 [D patent]) | - | E4 (tile shape) confirms it |
| `bandwidth` | 23.16 | 22.43 .. 23.88 | GB/s | inferred | nvidia_tma.md §4 and §7 (per-SM HBM share 3.35 TB/s / 132 = 25.4 GB/s [I]; plain loads reach 91-94 % of peak, die C median 91.2 %, CONC §4.1 [D measured]; TMA 'over 1800' of 2039 GB/s on H800, LUO §5.2 [D measured]) | 25.4 GB/s times an achieved fraction: low 0.883 (LUO's TMA floor on H800 PCIe), nominal 0.912 (CONC median, plain loads, H100 SXM), high 0.94 (CONC's top) [I] | E3 (all 132 SMs, HBM-resident, bytes in flight swept): the per-SM plateau |
| `latency` | 353 | 353 .. 706 | ns | measured | nvidia_tma.md §4 and §7 (HBM ~353 ns unloaded, single SM, plain loads, CONC §4.1 [D measured]) | low/nominal: the only published H100 SXM figure (unloaded, plain loads); high: twice it, an assumption standing for queueing under full load (no loaded TMA latency is published) | E1 (latency vs bytes per copy, HBM-resident) and E3 (loaded) |
| `in_flight` | 64 | 16 .. 256 | count | unknown | nvidia_tma.md §4 and §7 (max in-flight lines per TMA unknown; simulator surrogate max-inflight-lines = 64, SIMFA Table II [I]; ~9-10 KB in flight per SM to saturate HBM [I]) | nominal: SIMFA's surrogate (64 lines = 8 KiB); low/high: 4x either side, an assumption covering a surrogate that is not a measurement | E2/E3: outstanding-operation limit from the knee of GB/s against bytes in flight |
| `request_issue` | 0.5 | 0.25 .. 2 | cycles | unknown | nvidia_tma.md §4 and §7 (engine request rate unknown; surrogate cache-lines-per-cycle = 2, SIMFA Table II [I]) | nominal: the surrogate's 2 lines per cycle; low 2x faster, high 4x slower, an assumption | E2 (back-to-back 128 B copies, L2-resident): L2 lines per cycle per SM |
| `consumer_bandwidth` | 128 | - | B/cycle | measured | nvidia_tma.md §4 and §7 (SMEM bandwidth 127.4-127.9 B/clk/SM, LUO Table 5 [D measured]); §6 Consumer row | - | E7 (SMEM port contention) |
| `op_max_bytes` | 16384 | 8192 .. 232448 | bytes | inferred | nvidia_tma.md §3 and §4 (copies of >= 8-16 KB reach full throughput, LUO §5.2 [D measured]; at most 227 KB SMEM per thread block, HTG §1.4.1.1 [D]) | low/nominal: LUO's 8-16 KB per copy; high: a whole 227 KB SMEM block per copy [I] | - |
| `op_issue` | 10 | 2 .. 40 | cycles | unknown | nvidia_tma.md §7 (outstanding operations and issue rate unknown); §4 (SIMFA's 40-cycle common launch, a surrogate calibrated to LUO [I]) | an assumption: low 2 cycles (one uniform-datapath instruction pair), high SIMFA's 40-cycle common launch taken as fully serial, nominal between | E2 (cycles per issued operation, one SM) |
| `op_latency` | 170 | 40 .. 170 | cycles | measured | nvidia_tma.md §4 and §7 (TMA latency ~170 cycles above a plain load, incl. issue, expect-tx, arrive and wait, H800 PCIe, LUO §5.1 [D measured]; SIMFA split 40 launch + 130 tensor-map setup [I surrogate]) | high/nominal: LUO's measured overhead (tensor copies, H800); low: SIMFA's 40-cycle common launch alone, since a 1D bulk copy skips the descriptor setup (nvidia_tma.md §1, PAT1) | E1 (intercept of latency vs bytes, bulk vs tensor) on H100 SXM |
| `ops_in_flight` | 8 | 2 .. 16 | count | unknown | nvidia_tma.md §5 (pipeline depth, i.e. SMEM stages and barriers, is configurable per kernel) and §8 E6(e) (1-8 stages swept); outstanding TMA operations per SM unknown (§4) | an assumption: 1-2 copies per stage over 2-8 stages; nominal a 4-stage pipeline with two copies per stage | E3 (outstanding copies Q swept 1-64) and E6(e) |
| `job_setup` | 200 | 0 .. 1000 | cycles | unknown | nvidia_tma.md §7 (barrier costs: init, arrive.expect_tx, try_wait wake-up unknown; E6) | an assumption: about one operation overhead (LUO's ~170 cycles) for barrier init and descriptor prefetch, up to about six | E6 (a)-(d) |

## Not modelled

- L2 hits (the job is priced HBM-resident; down_proj-class weights of a whole model exceed the 50 MB L2, but state it per workload, nvidia_tma.md §6)
- SMEM port contention between the fill and the consumer warps or wgmma (E7, nvidia_tma.md §8)
- box-shape and swizzle penalties of tensor copies (priced as 1D bulk copies, nvidia_tma.md §4)
- a reorder buffer for a unit that relies on in-order return (nvidia_tma.md §6 Ordering)
- the software alternative (transform on CUDA cores after a plain copy; experiment E10 of nvidia_tma.md §8): the baseline here is the same unit-less copy, not the best software

## Checklist

Harness differences to state when projecting to `nvidia_tma_h100` (PROVISIONAL spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Clock | 300 MHz kernel clock | SM clock ~1.6-1.98 GHz | Re-time the unit's critical path in ASAP7 against ~0.5 ns, not 3.3 ns; this projection assumes it closes with its harness cycle counts. | nvidia_tma.md §6 Clock row |
| 2 | Request unit | AXI bursts of req_beats x 32/64 B, up to 16 or 64 beats | at most one 128 B L2 line per request, 32 B sectors | A harness request maps to several TMA memory requests; compare per byte, not per request. | nvidia_tma.md §6 Request unit row |
| 3 | Memory behind it | one HBM2 pseudo-channel; ~17 outstanding bursts, 287 ns | partitioned 50 MB L2 then HBM3; L2 258-744 clk (H800), HBM ~353 ns unloaded; per-SM share 25.4 GB/s | The harness has no cache: state whether the projected workload hits L2 (this spot prices HBM-resident data). | nvidia_tma.md §6 Memory row |
| 4 | Ordering | responses of one tag in request order; tags may interleave | no ordering within an operation or between operations | A unit relying on in-order return needs an added reorder buffer, sized by bytes in flight (~9-10 KB per SM); not priced. | nvidia_tma.md §6 Ordering row |
| 5 | Back-pressure | the unit must not refuse responses; credits | responses written at the destination SM; barrier updated without the TMAU | Same rule: good fit. | nvidia_tma.md §6 Back-pressure row |
| 6 | Consumer | stream out (sink/drain/throttled), OUT_W lanes | SMEM writes (128 B/clk/SM, shared), consumed after the mbarrier phase by wgmma in a swizzled layout | Model the consumer as a 128 B/clk port plus a phase barrier; completion is per operation, not per beat. An expanding transform writes more SMEM bytes than it reads. | nvidia_tma.md §6 Consumer row, §5 B |
| 7 | Control and side data | cfg_* plus a host-written side table, 1-cycle read | 128 B descriptor plus <= 5 coordinates per instruction | Side-table reads per element have no TMA precedent: count them as a new interface. | nvidia_tma.md §6 Control row |
| 8 | Concurrency | one unit on one port | one engine per SM [I], 132 in parallel sharing L2/HBM | Multiply per-unit area and power by 132; the per-unit bandwidth target is about 1/132 of the device. | nvidia_tma.md §6 Concurrency row |
| 9 | Issue cost | host-started job | ~170 cycles of overhead per operation | Fold the fixed operation cost into small transfers (priced: op_latency, op_issue). | nvidia_tma.md §6 Issue cost row |
| 10 | Process | FPGA LUTs | TSMC 4N [U]; proxy ASAP7 | Area and timing come from the replay/ASAP7 step, not FPGA resources. | nvidia_tma.md §6 Process row |

