# Landing spot `hbm2_controller_u280`: A unit inside the U280 HBM2 controller (frontend, scheduler or return path)

**PROVISIONAL**. Generated from `agentsparse/project/spots/hbm2_controller_u280.toml` by `asp project spots --spot hbm2_controller_u280 --markdown`; edit the TOML, not this page.

The same HBM2 pseudo-channel the harness reads, but with the unit inside the controller
(positions P2-P4 of the profile): it sees 32 B DRAM transactions after burst splitting, runs
in the 450 MHz AXI domain of the hard IP, and its requests sit in the controller's queues
instead of behind the platform's 17-burst limit. The U280's controller is fixed silicon, so
this spot cannot be built on the card; it is priced from vendor documentation, the deployed
IP configuration and published U280 measurements.

- **Placement:** P2-P4 of memory_controller.md §1: frontend before the scheduler, in the scheduler, or on the read return path after ECC.
- **Scope priced:** one HBM2 pseudo-channel, one unit instance
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/memory_controller.md`
- **Request size:** `request_bytes` is a fixed fetch unit (`atom`): a shorter read is rounded up to it on the port
- **Ordering:** Returns in order of arrival at the controller whatever the ID; a P4 unit below the reorder point sees command-issue order, which neither the harness nor the port shows (memory_controller.md §6 row 4).
- **Backpressure:** None on read data at the controller core: a P4 unit must accept one 32 B burst per 450 MHz cycle or sit behind a FIFO at the port (memory_controller.md §5, item 1).

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 450 | - | MHz | documented | memory_controller.md §1 and §6 row 1 (USER_AXI_CLK_FREQ=450 in the deployed HBM IP configuration [C]; PG276 [D]) | - | ASAP7 run of the unit at a 2.2 ns clock (does it close?) |
| `request_bytes` | 32 | - | bytes | documented | memory_controller.md §3 (DRAM transaction 32 B: 64-bit pseudo-channel x BL4, PG276 [D]) | - | - |
| `bandwidth` | 14.4 | - | GB/s | documented | memory_controller.md §4a (peak per pseudo-channel 14.4 GB/s = 32 B x 450 MHz, PG276 /Raw-Throughput-Evaluation [D]) | - | - |
| `residual` | 0.07 | 0.07 .. 0.085 | fraction | documented | memory_controller.md §4a (refresh loss approximately 7 %, PG276 [D]; Shuhai achieved 13.27 GB/s per PC sequential [D]) | low/nominal: PG276's 7 % refresh loss; high: Shuhai's 13.27 GB/s of 14.4 GB/s, i.e. 14.4 / 13.27 - 1 = 0.085 [I] | card: latency histogram over time (Shuhai method), memory_controller.md §7 |
| `latency` | 122 | 106.7 .. 247 | ns | documented | memory_controller.md §4a (PG276 Table 2: 110 / 128 memory clocks minimum with global addressing on, deployed switch on, so >= 122 / 142 ns [D, C]; Shuhai idle page hit 106.7 ns switch off [D]) | low: Shuhai's idle page hit with the switch off (106.7 ns); nominal: PG276's open-page minimum with the switch on (122 ns); high: PG276's closed-page minimum (142 ns) times the card's loaded/unloaded round-trip ratio at 4 streams (150 / 86 = 1.74, harness README), 247 ns [I]; PG276: 'a maximum latency cannot be provided' | not reachable on the card below the port (PHY-only mode, memory_controller.md §5); a Shuhai-style pointer chase with the switch off bounds it |
| `in_flight` | 64 | 12 .. 76 | count | documented | memory_controller.md §4a and §6 row 3 (port accepts 64 read transactions, PG276 [D]; 12-entry controller queue plus 64-entry reorder queue, both on in the deployed bitstream [D, C]) | low: the 12-entry controller command queue alone; nominal: PG276's 64 reads per port; high: 12 + 64 [I: which bound a P2 unit meets is not documented] | not measurable on the card (the platform caps the kernel at 17, §8 q1); simulation behind a Ramulator-style backend (§7 proposal) |

## Not modelled

- ECC scrubbing bandwidth (on in the deployed bitstream; its cost is unknown, memory_controller.md §6 row 8)
- bank-group alternation and row conflicts of the unit's address stream (eta_bank; needs a bank-level model, memory_controller.md §7)
- writes and read/write turnaround (memory_controller.md §6 row 7)
- the lateral switch (one pseudo-channel only; lateral traffic is capped at 50 %, §6 row 9)

## Checklist

Harness differences to state when projecting to `hbm2_controller_u280` (PROVISIONAL spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Position and clock | 300 MHz kernel domain, 256-bit AXI bursts of 1-16 beats [M] | 450 MHz AXI / 900 MHz memory; sees 32 B transactions after burst splitting [C] | At P4 the unit must sustain 14.4 GB/s, 1.5x the harness's 9.6 GB/s per port; keeping up at 300 MHz does not show it keeps up here. | memory_controller.md §6 row 1 |
| 2 | Round trip | 287 ns [M] | >= 122 ns hard IP (PG276 110 memory clocks) of which 16-44 ns DRAM core | About 165 ns of the harness's round trip is platform (SmartConnect, register slice, clock crossing, the kernel's master); Little's-law sizing from harness numbers overstates what a controller-side unit needs by about 2x. | memory_controller.md §6 row 2 [I; the split is U] |
| 3 | Concurrency | 17 outstanding bursts [M] | controller queue 12 + reorder 64; port 64 [D, C] | A P2/P3 unit's requests enter the reorder window; the harness unit cannot see bank state and cannot be reordered past the platform's 17. | memory_controller.md §6 row 3 |
| 4 | Ordering | each tag in order, tags interleaved freely (a worst case) | arrival order at the controller whatever the ID; below the reorder point, issue order | A unit that passes the harness passes the port; a P4 unit sees command-issue order, which neither shows. | memory_controller.md §6 row 4 |
| 5 | Backpressure | the consumer may stall and the memory waits | no P4 position allows a stall | Replace 'consumer stall' with 'unit must buffer or run at the burst rate'. | memory_controller.md §6 row 5, §5 item 1 |
| 6 | Bank model | none in the default preset; bank preset row \| 16 banks \| 1 KiB column | deployed map R(27:14) BG1(13) BA(12:11) CA(10:6) BG0(5) [C] | Most of the locality benefit on the card is controller behaviour (look-ahead, reorder), not DRAM physics; this spot prices no bank effects. | memory_controller.md §6 row 6 |
| 7 | Writes | sink mode is read-only | read/write grouping and turnaround | Simulation was 1.24-1.59x optimistic in drain mode on the card; this spot prices reads only. | memory_controller.md §6 row 7 [M] |
| 8 | Refresh, ECC, scrubbing | not modelled (2 % residual) | 7 % refresh [D]; ECC scrubbing on [C], bandwidth unknown | Refresh is in the residual range; scrubbing is not priced. | memory_controller.md §6 row 8 |
| 9 | Switch | one PC, direct port | lateral traffic capped at 50 % [D] | A multi-PC unit must state its traffic pattern; this spot prices one PC. | memory_controller.md §6 row 9 |
| 10 | Area and timing | FPGA LUTs at 300 MHz | ASIC logic in a hardened block at the controller clock | The fabric number says nothing here; quote the ASAP7 result at the controller clock. | memory_controller.md §6 row 10 |

