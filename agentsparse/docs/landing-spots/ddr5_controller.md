# Landing spot `ddr5_controller`: A unit inside a DDR5 memory controller (one 32-bit subchannel)

**PROVISIONAL**. Generated from `agentsparse/project/spots/ddr5_controller.toml` by `asp project spots --spot ddr5_controller --markdown`; edit the TOML, not this page.

A unit in the frontend, scheduler or return path of a DDR5 controller, priced per 32-bit
subchannel at DDR5-4800. DRAM timings are backed by a Micron datasheet; the controller's own
latency, queue depth, clock and address map are not public and are carried as ranges built
from the U280 controller and simulator defaults.

- **Placement:** P2-P4 of memory_controller.md §1, in a DDR5 controller.
- **Scope priced:** one DDR5 32-bit subchannel, one unit instance
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/memory_controller.md`
- **Request size:** `request_bytes` is a fixed fetch unit (`atom`): a shorter read is rounded up to it on the port
- **Ordering:** Controller-specific [U]; in a reordering controller data return in command-issue order (memory_controller.md §5 item 2).
- **Backpressure:** None on read data at the controller core (memory_controller.md §5 item 1).

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 600 | 300 .. 1200 | MHz | unknown | memory_controller.md §6 row 1 (DDR5 controller clocks are [U]); §7 (BW_pc 19.2 GB/s per 32-bit subchannel at 4800) | inferred here: 19.2 GB/s is one 32 B word per cycle at 600 MHz (nominal) or one 64 B transaction per cycle at 300 MHz (low); high = 2x nominal. Not a documented clock. | vendor IP briefs (memory_controller.md §8 q5); ASAP7 run of the unit at the chosen clock |
| `request_bytes` | 64 | - | bytes | documented | memory_controller.md §3 (Ramulator 2.1 DDR5 preset tx_bytes = 16 x 32 / 8 = 64 B [C]) and §7 | - | - |
| `bandwidth` | 19.2 | 19.2 .. 25.6 | GB/s | inferred | memory_controller.md §7 (19.2 GB/s per 32-bit subchannel at 4800 [I]); near_data_nodes.md §2B (Structera A: DDR5 up to 6400 MT/s [D]) | nominal/low: DDR5-4800 (the Ramulator preset of §4b); high: DDR5-6400 x 4 B = 25.6 GB/s [I] | - |
| `residual` | 0.076 | - | fraction | inferred | memory_controller.md §7 (f_ref 295/3900 ~ 7.6 % at 16 Gb [I]; Micron 16Gb DDR5 tREFI 3.9 us [D]) | - | - |
| `latency` | 115.6 | 37.5 .. 264.1 | ns | unknown | memory_controller.md §7 (L_ctrl [U]; L_dram 17.5 / 31.6 / 45.8 ns [I], Micron tAA = tRCD = tRP = 16 ns [D]); §4c (gem5 static 10 + 10 ns [C]); near_data_nodes.md §4 (host-side local DDR5 idle latency 111-114 ns, MLC [D]) | assembled as L_ctrl + L_dram: low = gem5's 20 ns + a row hit (37.5); nominal = the U280's ~84 ns + a closed bank (115.6); high = (~106 ns + a conflict) x 1.74, the card's loaded/unloaded ratio (264.1). The nominal is probably high: a host's whole idle path to local DDR5 measures 111-114 ns including its cache hierarchy. | not public (memory_controller.md §8 q5); a Ramulator 2.1 trace replay gives L_dram per stream |
| `in_flight` | 32 | 12 .. 76 | count | unknown | memory_controller.md §7 (N_q [U]) and §4c (Ramulator 32, gem5 read queue 32 [C]; U280 12 + 64 [D]) | nominal: the simulators' 32-entry read queue; low/high: the U280's controller queue alone (12) and with its reorder queue (76), as stand-ins | not public (memory_controller.md §8 q5) |

## Not modelled

- bank and row behaviour under an undocumented (often XOR-hashed) address map (memory_controller.md §7)
- writes and read/write turnaround (watermarks 0.8/0.2 in Ramulator, §6 row 7)

## Checklist

Harness differences to state when projecting to `ddr5_controller` (PROVISIONAL spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Position and clock | 300 MHz kernel domain, 256-bit AXI bursts of 1-16 beats [M] | controller clock [U]; 64 B transactions | At P4 the unit must sustain 19.2 GB/s per subchannel, 2x the harness port; a 512 B harness burst is 8 DDR5 transactions. | memory_controller.md §6 row 1, §3 |
| 2 | Round trip | 287 ns, about 165 ns platform [M, I] | controller + DRAM only; L_ctrl unknown | The latency here is a range; harness latency hiding was tested under a longer round trip. | memory_controller.md §6 row 2, §7 |
| 3 | Concurrency | 17 outstanding bursts [M] | controller queue [U] | The unit's requests enter a reorder window the harness does not have. | memory_controller.md §6 row 3 |
| 4 | Ordering and backpressure | per-tag order; consumer may stall | issue order below the reorder point; no stall at P4 | The unit must tolerate reordering and run at the burst rate or buffer. | memory_controller.md §6 rows 4-5 |
| 5 | Bank model and address map | U280 map | undocumented, XOR hashing common [U] | eta_bank is not priced. | memory_controller.md §7 |
| 6 | Writes, refresh, ECC | read-only sink, 2 % residual | read/write groups with turnaround; 7.6 % refresh | Only refresh is priced. | memory_controller.md §6 rows 7-8, §7 |
| 7 | Area and timing | FPGA LUTs at 300 MHz | ASIC logic at the controller clock | Quote the ASAP7 result at the controller clock. | memory_controller.md §6 row 10 |

