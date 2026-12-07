# Landing spot `cxl_type3_expander`: A unit in a CXL type-3 expander's controller, delivering over the link to the host

**PROVISIONAL**. Generated from `agentsparse/project/spots/cxl_type3_expander.toml` by `asp project spots --spot cxl_type3_expander --markdown`; edit the TOML, not this page.

A unit in the controller of a CXL memory expander, between device DRAM and the CXL link
(placements P1/P2 of the profile). It reads device DRAM itself and what it delivers crosses
the link to the host, so the link, not the device DRAM, is usually the bound: a unit that
reduces bytes on the link is what published CXL near-data work targets. The job pays an
offload command and the link's load-to-use once. No CXL device was available (the U280 host
has none); every number is from published measurements of real expanders or from
simulation papers.

- **Placement:** P1/P2 of near_data_nodes.md §5: between the link front-end and the DRAM scheduler of a type-3 controller, issuing its own device reads.
- **Scope priced:** one CXL type-3 expander and its host link, one job = one offloaded command
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/near_data_nodes.md`
- **Request size:** `request_bytes` is a fixed fetch unit (`atom`): a shorter read is rounded up to it on the port
- **Ordering:** CXL.mem ordering between concurrent requests is not established from public sources [U] (near_data_nodes.md §3); host requests may complete out of order.
- **Backpressure:** The host consumes over the link at its rate; the device must not exceed link credits (CRC/retry and credit return not modelled, near_data_nodes.md §6).

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 2000 | 1000 .. 2000 | MHz | inferred | near_data_nodes.md §4 and §7 (TRACE controller in ASAP7 at 2 GHz, S8 [D, synthesis]; M2NDP NDP units at 2 GHz, 1 GHz costs 10 % performance, S7 [D, simulation]) | the two models' clocks: 2 GHz, and M2NDP's 1 GHz sensitivity point | E3: ASAP7 synthesis of the unit at 2 GHz with a 64/128 B per cycle datapath |
| `request_bytes` | 64 | - | bytes | documented | near_data_nodes.md §3 (DRAM access granularity behind the controller 64 B for DDR5, S7 §III-E [D]; CXL.mem 64 B lines) | - | - |
| `bandwidth` | 200 | 76.8 .. 409.6 | GB/s | inferred | near_data_nodes.md §2B and §7 (Structera A: 4 DDR5 channels up to 6400 MT/s, up to 200 GB/s, S21 [D vendor]; M2NDP models 32-channel LPDDR5 at 409.6 GB/s, S7 [D, simulation]); §4 (the four measured expanders have 2-4 channels, S3 [D]) | low: two DDR5-4800 channels (2 x 38.4 GB/s) as in the two-channel devices of S3 [I]; nominal: Structera A; high: M2NDP's modelled device | - |
| `latency` | 35.5 | 35.5 .. 81.3 | ns | inferred | near_data_nodes.md §3 and §4 (device-local controller service time 71 cycles = 35.5 ns at 2 GHz for a plain type-3 controller incl. a 58-cycle DRAM window, TRACE ASAP7 model, S8 §IV-E [D]); memory_controller.md §4b (DDR5 row conflict 45.8 ns [I]) | low/nominal: TRACE's plain controller (a model, metadata hit, no queueing); high: that plus a DDR5 row conflict, a stand-in for queueing [I] | not measurable without a CXL device; E3 gives the unit's added cycles at 2 GHz |
| `in_flight` | 64 | 16 .. 128 | count | unknown | near_data_nodes.md §5 P2 and §6 row 1 (outstanding requests device-specific [U]; 64 µthread slots per NDP unit in M2NDP, S7 [D, simulation]) | nominal: M2NDP's 64 slots; low 1/4 and high 2x of it, an assumption | vendor data only (near_data_nodes.md §8) |
| `consumer_bandwidth` | 23 | 18 .. 52 | GB/s | measured | near_data_nodes.md §4 and §7 (MLC bandwidth of four real CXL 1.1 expanders: 24 / 22 / 18 / 52 GB/s, S3 Table 1 [D measured]; link ~32 GB/s per direction at x8, ~64 at x16 Gen5, S1 [D]) | the four measured devices; nominal their median (23 GB/s) [I] | E2: MLC bandwidth to the CXL NUMA node on a CXL-capable Xeon |
| `job_offload` | 1000 | 150 .. 2000 | ns | inferred | near_data_nodes.md §2B and §7 (offload over CXL.io/PCIe '~1 us or higher' vs memory-mapped CXL.mem commands with load-to-use 'as low as ~150 ns', M2NDP S7 §II-A citing others [D-secondary]) | low: a memory-mapped CXL.mem command (M2NDP); nominal: the CXL.io path; high: 'or higher' read as up to 2 us, an assumption | not measurable without a CXL device (near_data_nodes.md §7); the U280's XRT kernel-start cost is a pessimistic PCIe analogue |
| `job_link_latency` | 255 | 214 .. 394 | ns | measured | near_data_nodes.md §4 and §7 (host idle load-to-use of four CXL expanders: 214 / 271 / 394 / 239 ns, MLC, S3 Table 1 [D measured]) | the four measured devices; nominal their median (255 ns) [I] | E2: MLC idle latency to the CXL node |

## Not modelled

- coherence (HDM-DB back-invalidation): unknown everywhere in the sources (near_data_nodes.md §7)
- link CRC/retry and credit return (near_data_nodes.md §6)
- a passive-expander baseline the host reads directly (no offload command, host-side outstanding misses): here the baseline is the same job through the same offload path
- tail latency (p99.99 > 700 ns to > 1 us, near_data_nodes.md §4)

## Checklist

Harness differences to state when projecting to `cxl_type3_expander` (PROVISIONAL spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Memory | U280 HBM2 pseudo-channel, 32 B beats, 9.6 GB/s per port at 300 MHz | DDR5/LPDDR5 channels at 25.6-51.2 GB/s each, 64/32 B granules | Bandwidth per port in the harness is lower than one DDR5 channel. | near_data_nodes.md §6 P2 row (1) |
| 2 | Round trip | 86 cycles = 287 ns at 300 MHz | ~29 ns DRAM window + queueing in a 2 GHz controller | The harness has more latency to hide per request: conservative on latency hiding, not on bandwidth. | near_data_nodes.md §6 P2 row (2), §7 |
| 3 | Outstanding requests | 17 per port | device-specific [U] | Priced as a range around M2NDP's 64 slots. | near_data_nodes.md §6 P2 row (3) |
| 4 | Clock | 300 MHz | 1-2 GHz | The unit's cycles are assumed to hold at the controller clock; E3 (ASAP7 at 2 GHz) checks it. | near_data_nodes.md §6 P2 row (4) |
| 5 | Consumer | stream out, sink/drain/throttled | the host over a 32-64 GB/s per direction link (18-52 GB/s measured) | Model the consumer as throttled at the link:device ratio; priced as consumer_bandwidth. | near_data_nodes.md §6 P2 row (5) |
| 6 | Channels | one port per unit instance | 4-32 channels per device | The device DRAM bound is the whole device; the harness measured one port. | near_data_nodes.md §6 P2 row (6) |
| 7 | Who issues requests | the unit chooses its addresses | transparent placement (P1): host-chosen 64 B line requests; offloaded kernel (P2): the unit | This spot prices P2. A transparent unit must be fed a captured host line-address trace and needs a per-request latency counter (not in the harness contract). | near_data_nodes.md §1 key structural fact, §6 P1 row |
| 8 | Link and coherence | no CXL link in the loop (U280: PCIe Gen4 x8 + CCIX, no CXL); no coherence agent | CXL.mem with HDM-H or HDM-DB coherence | Coherence is assumed away; state it. | near_data_nodes.md §6 general differences, §7 |
| 9 | Area and timing | FPGA fabric | ASIC controller logic | Area and clock come from the ASAP7 flow; compare with TRACE's 71/84/89 cycles and 6.66/7.14 mm2 at the same PDK and clock. | near_data_nodes.md §6 general differences, §8 E3 |

