# Landing spot `hbm3_controller`: A unit inside an HBM3 memory controller (one pseudo-channel)

**PROVISIONAL**. Generated from `agentsparse/project/spots/hbm3_controller.toml` by `asp project spots --spot hbm3_controller --markdown`; edit the TOML, not this page.

A unit in the frontend, scheduler or return path of an HBM3 controller, priced per
pseudo-channel. No HBM3 controller is documented: the DRAM timings come from simulator
presets (no primary source; JESD238 is paywalled), the controller's fixed latency and queue
depth are unknown and carried as ranges built from the U280 controller and from simulator
defaults. Read every result as "what would have to hold", not as a forecast.

- **Placement:** P2-P4 of memory_controller.md §1, in an HBM3 controller.
- **Scope priced:** one HBM3 pseudo-channel at 6.4 Gb/s, one unit instance
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/memory_controller.md`
- **Request size:** `request_bytes` is a fixed fetch unit (`atom`): a shorter read is rounded up to it on the port
- **Ordering:** Vendor-specific [U]; inside a reordering controller data return in command-issue order (memory_controller.md §5 item 2).
- **Backpressure:** None on read data at the controller core (memory_controller.md §5 item 1): a P4 unit must run at the burst rate or buffer.

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 800 | 400 .. 1600 | MHz | unknown | memory_controller.md §6 row 1 (DDR5/HBM3 controller clocks are [U]); §7 (BW_pc 25.6 GB/s per PC) | inferred here: 25.6 GB/s is one 32 B transaction per cycle at 800 MHz (nominal) or one 64 B word per cycle at 400 MHz (low); high = 2x nominal headroom. Not a documented clock. | vendor IP briefs or Hot Chips controller talks (memory_controller.md §8 q5); ASAP7 run of the unit at the chosen clock |
| `request_bytes` | 32 | - | bytes | documented | memory_controller.md §3 (Ramulator 2.1 HBM3 preset tx_bytes = 8 x 32 / 8 = 32 B [C]) and §7 | - | - |
| `bandwidth` | 25.6 | - | GB/s | inferred | memory_controller.md §7 (BW_pc 25.6 GB/s per PC at 6.4 Gb/s [I], from 819 GB/s per stack in the JESD238 press release) | - | - |
| `residual` | 0.09 | 0.045 .. 0.09 | fraction | inferred | memory_controller.md §7 (f_ref 350/3900 ~ 9 % for 8 Gb channels, all-bank refresh [I, Ramulator]; less with per-bank refresh) | high/nominal: the all-bank figure; low: half of it, an assumption standing for per-bank refresh, whose saving the profile does not quantify | a primary HBM3 datasheet (tRFC, tREFI) or vendor controller data |
| `latency` | 117.1 | 33.8 .. 270.4 | ns | unknown | memory_controller.md §7 (L_ctrl [U]; gem5's 20 ns is a modelling default, §4c [C]; U280 L_ctrl ~84 ns switch off / ~106 ns on [I]) and §4b (Ramulator HBM3 hit / closed / conflict 13.8 / 33.1 / 49.4 ns [C, I]) | assembled here as L_ctrl + L_dram: low = gem5's 20 ns + a row hit (33.8 ns); nominal = the U280's ~84 ns (switch off) + a closed bank (117.1 ns); high = (the U280's ~106 ns + a conflict) x 1.74, the card's loaded/unloaded ratio (270.4 ns). The U280 controller stands in for an unknown HBM3 one. | not public (memory_controller.md §8 q4, q5); a Ramulator 2.1 run of the unit's address trace gives L_dram per stream |
| `in_flight` | 32 | 12 .. 76 | count | unknown | memory_controller.md §7 (N_q [U]; Ramulator 32 [C]) and §4c (U280 12-entry controller queue + 64 reorder [D]) | nominal: Ramulator 2.1's read buffer (32); low/high: the U280 controller queue alone (12) and with its reorder queue (76), as stand-ins | not public (memory_controller.md §8 q5) |

## Not modelled

- bank and row behaviour of the unit's address stream under an unknown vendor address map (eta_bank, memory_controller.md §7)
- writes and read/write turnaround
- the half-clock HBM3 command rules (memory_controller.md §4b)

## Checklist

Harness differences to state when projecting to `hbm3_controller` (PROVISIONAL spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Position and clock | 300 MHz kernel domain, 256-bit AXI bursts of 1-16 beats [M] | controller clock [U]; sees 32 B transactions after burst splitting | At P4 the unit must sustain 25.6 GB/s, 2.7x the harness's 9.6 GB/s per port. | memory_controller.md §6 row 1 |
| 2 | Round trip | 287 ns, about 165 ns of it platform [M, I] | controller + DRAM only; L_ctrl unknown | Little's-law sizing from harness numbers overstates what a controller-side unit needs; the latency here is a range, not a number. | memory_controller.md §6 row 2, §7 |
| 3 | Concurrency | 17 outstanding bursts [M] | the controller's queue, depth unknown (Ramulator 32) | The unit's requests would enter a reorder window the harness does not have. | memory_controller.md §6 row 3, §7 |
| 4 | Ordering | each tag in order, tags interleaved freely | command-issue order below the reorder point | A P4 unit sees requests out of program order. | memory_controller.md §6 row 4, §5 item 2 |
| 5 | Backpressure | the consumer may stall | no stall at P4 | The unit must buffer or run at the burst rate. | memory_controller.md §6 row 5 |
| 6 | Bank model and address map | U280 map, no bank model by default | vendor-specific map [U] | eta_bank is not priced; simulate the unit's address trace with a target preset (Ramulator MOP4CLXOR as a stand-in). | memory_controller.md §7 (address map, eta_bank) |
| 7 | DRAM timings | U280 HBM2 at 1.8 Gb/s | HBM3 6.4 Gb/s; simulators disagree (tRCD 14 vs 19.4 ns), no primary source | Carry the simulator spread as uncertainty; this spot's latency range does. | memory_controller.md §4b, §8 q4 |
| 8 | Writes, refresh, ECC | read-only sink, 2 % residual | read/write turnaround; refresh 4.5-9 %; ECC unknown | Only refresh is priced. | memory_controller.md §6 rows 7-8, §7 |
| 9 | Area and timing | FPGA LUTs at 300 MHz | ASIC logic at the controller clock | Quote the ASAP7 result at the controller clock, not FPGA resources. | memory_controller.md §6 row 10 |

