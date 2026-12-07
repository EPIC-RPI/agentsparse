# Landing spot `intel_dsa_v1`: The job done by one Intel DSA 1.0 device as a batch of descriptors

**PROVISIONAL**. Generated from `agentsparse/project/spots/intel_dsa_v1.toml` by `asp project spots --spot intel_dsa_v1 --markdown`; edit the TOML, not this page.

An on-die memory-to-memory engine on 4th/5th Gen Xeon. Software submits 64 B descriptors;
DSA 1.0 has no gather or selection operation, so a selected job is one Memory Move
descriptor per contiguous block in a batch, and a dense job is one descriptor. The unit's own
logic (its fixed cycles) is assumed to run inside the engine as a new operation (placement 1
of the profile), which has no precedent and no published engine clock. Every performance
number is a third-party measurement or a figure read-off (about +-20 %); none is ours.

- **Placement:** Placement 1 (a new operation between the read and write stages) for the unit's logic, priced as placement 2 on DSA 1.0 (one Memory Move per block in a batch); intel_dsa.md §5.
- **Scope priced:** one DSA 1.0 device on one socket, local DRAM, one job = one batch
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/intel_dsa.md`
- **Request size:** `request_bytes` is a fixed fetch unit (`atom`): a shorter read is rounded up to it on the port
- **Ordering:** Descriptors may run in any order; write order only within one engine, WQ and TC; the completion record follows all data writes (intel_dsa.md §3 Ordering).
- **Backpressure:** From read buffers and the write path, not a ready signal; the output is written to memory (or LLC with a cache hint), not streamed to a consumer (intel_dsa.md §6).

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 1000 | 500 .. 2000 | MHz | unknown | intel_dsa.md §5 (d) (engine clock f is [U]; the profile's example uses 1 GHz) and §4 (engine clock not published) | an assumption: the profile's 1 GHz example, 2x either side; only the unit's own fixed cycles depend on it | not observable (intel_dsa.md §7: would need Intel disclosure); state the unit's ASAP7 fmax instead |
| `request_bytes` | 64 | - | bytes | documented | intel_dsa.md §3 and §7 (reads in 64 B lines, 32 B chunks possible on unaligned edges, S1 §8.1.5 [D]) | - | - |
| `bandwidth` | 30 | 30 .. 31.1 | GB/s | measured | intel_dsa.md §4 and §7 (single-device copy ceiling ~30 GB/s, 'inherent I/O fabric limit', S11 §4.2 [M]; 29 GiB/s = 31.1 GB/s on Xeon Max, S12 §4.2.1 [M]) | the two published single-device ceilings (SPR, Xeon Max) | a DSA-equipped Xeon: dsa-perf-micros async, large size, 1 PE (intel_dsa.md §8 experiment 1) |
| `latency` | 100 | 100 .. 228 | ns | inferred | intel_dsa.md §4 (read-buffer arithmetic: 48 buffers covering ~30 GB/s hide ~100 ns if a buffer holds 64 B [I]); near_data_nodes.md §4 (local DDR5 idle latency 111-114 ns, MLC [D]) | low/nominal: the profile's read-buffer plausibility check; high: twice the 114 ns local DDR5 idle latency, an assumption for loaded DRAM | read-buffer sweep (8-64 allowed) on a DSA host: the latency the buffers hide |
| `in_flight` | 48 | 48 .. 64 | count | documented | intel_dsa.md §3 and §7 (a group reaches peak 'with 48 or more read buffers', S8 §3.2.2 [D]; 64 read buffers in an example device listing, S10 [D-ex]); buffer size [U], taken as one 64 B line | the documented peak threshold and the example device's count | read GRPCAP / sweep read buffers allowed (intel_dsa.md §7) |
| `op_max_bytes` | 2147483648 | - | bytes | documented | intel_dsa.md §3 Limits (max transfer size 2^GENCAP[20:16]; 2,147,483,648 B in an example listing, S10 [D-ex]) | - | - |
| `op_issue` | 50 | 13.9 .. 62.5 | ns | inferred | intel_dsa.md §4 and §7 (rate of small descriptors ~20 M/s per PE at 256 B, ~60 M/s with 4 PEs, S11 Fig. 7 [F, about +-20 %]) | nominal: 1 / 20 M/s (one PE); low: 1 / (60 M/s x 1.2) with 4 PEs and the read-off tolerance; high: 1 / (20 M/s x 0.8) | dsa-perf-micros async, batch 64, 1 to 4 PEs (intel_dsa.md §8 experiment 1) |
| `op_latency` | 0 | - | ns | inferred | intel_dsa.md §7 (per-descriptor device latency is inside t_dev0, priced once per job as job_round_trip; a descriptor's own memory latency is the latency coefficient) | - | - |
| `ops_in_flight` | 32 | 32 .. 64 | count | inferred | intel_dsa.md §4 (WQ depth ~32 entries gives near-maximum throughput, S11 G6 [M]; total WQ entries 64 in an example listing, S10 [D-ex]) | the measured knee (32) and the example device's total WQ entries (64) | read ENGCAP (descriptors in progress per engine, intel_dsa.md §7) |
| `job_round_trip` | 1200 | 880 .. 1560 | ns | inferred | intel_dsa.md §4 and §7 (sync round trip per descriptor at <= 4 KB ~1.1-1.3 us, memmove, batch 1, local DRAM, S11 Fig. 3 / 6a [F]; includes submit, device latency and completion) | the read-off 1.1-1.3 us widened by the profile's +-20 % figure tolerance (0.88-1.56 us) | dsa-perf-micros sync, batch 1, size sweep (intel_dsa.md §8 experiment 1); the U280 host (AMD) has no DSA |

## Not modelled

- the write half's cache placement and DDIO effects (intel_dsa.md §6 item 5, §4 'leaky DMA')
- address translation misses and page faults (cost unknown, 'higher than CPU faults', intel_dsa.md §3)
- the 512-descriptor batch limit (example value): a longer job needs several batches, assumed overlapped (intel_dsa.md §3 Limits)
- interference with cores sharing the memory bandwidth (2 DSAs fall from 48 to 39 GiB/s against AVX-512 streams, intel_dsa.md §4)

## Checklist

Harness differences to state when projecting to `intel_dsa_v1` (PROVISIONAL spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Addresses | physical byte addresses | virtual addresses through IOMMU and ATC, possible faults | Translation misses and faults are not priced; state that buffers are pre-touched. | intel_dsa.md §6 memory-path item 1 |
| 2 | Memory | one HBM pseudo-channel through AXI | coherent host DRAM, CXL or HBM through the fabric; lines may come from LLC | This spot prices local DRAM; state the source memory. | intel_dsa.md §6 memory-path item 2 |
| 3 | Outstanding reads | ~17 outstanding bursts, 287 ns, 32 B beats, bursts <= 16 beats | 48-64 read buffers per group | Occupancy is priced on the read buffers, buffer size assumed one 64 B line. | intel_dsa.md §6 memory-path item 3 |
| 4 | Request size | req_beats x BEAT_W bursts | 64 B lines (32 B chunks on unaligned edges) | Compare per byte; unaligned blocks read extra data. | intel_dsa.md §6 memory-path item 4 |
| 5 | Output | stream to a consumer | writes to memory, completion record, write placement hint | DSA's write half and cache placement have no harness stand-in; the ceiling used is the measured copy rate. | intel_dsa.md §6 memory-path item 5 |
| 6 | Per-job overhead | zero | ~1.1-1.3 us sync round trip; ~50 ns per descriptor async | Priced: job_round_trip once per job, op_issue per descriptor. | intel_dsa.md §6 memory-path item 6 |
| 7 | Ceiling | 9.6 GB/s per port | ~30 GB/s per device, fabric-bound, shared with cores | A single device's ceiling; interference with cores is not priced. | intel_dsa.md §6 memory-path item 7 |
| 8 | Selection | the unit decides what to fetch from data | DSA 1.0 has no selection: a precomputed block list as a batch of Memory Moves (3.0 adds Gather Copy from an SGL) | Data-dependent selection inside DSA is a new operation with no precedent; it must be stateless per descriptor and resumable after faults. | intel_dsa.md §5 placement 1 (a)-(e), placement 2 |

