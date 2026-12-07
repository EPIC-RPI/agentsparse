# Landing spot `u280_hbm_port`: The group's U280 HBM2 pseudo-channel port, as measured

**Reference (measured)**. Generated from `agentsparse/project/spots/u280_hbm_port.toml` by `asp project spots --spot u280_hbm_port --markdown`; edit the TOML, not this page.

The place the memory-path harness actually runs: a hand-written AXI3 read master on one HBM2
pseudo-channel of the Alveo U280, 256-bit beats at the 300 MHz kernel clock, bursts of at
most 16 beats, behind the Vitis platform's HBM memory subsystem. Projecting here is the
harness's own request-pricing model; it is the reference every provisional spot is read
against.

- **Placement:** P1 of memory_controller.md §1: port side, outside the hard controller (kernel m_axi -> HMSS SmartConnect -> HBM hard IP).
- **Scope priced:** one HBM2 pseudo-channel port, one unit instance
- **Nearest harness:** memory-path
- **Profile:** `docs/landing-spots/profiles/memory_controller.md`
- **Request size:** `request_bytes` is an upper limit (`max`): a shorter request moves only its own bytes
- **Ordering:** Per-tag in order; the hard IP returns everything in arrival order at the controller whatever the AXI ID (memory_controller.md §3, PG276).
- **Backpressure:** The consumer may stall (out_ready); the memory model waits. The unit must not refuse responses it asked for (credits).

## Coefficients

| Coefficient | Value | Range | Unit | Status | Source | Range origin | How to measure |
|---|---|---|---|---|---|---|---|
| `clock_mhz` | 300 | - | MHz | measured | memory_controller.md §4a (kernel clock 300 MHz, platform default, UG1120 [D]; the card [M]); estimators/hbm_pricing.py axi3_hbm_pc_256 | - | - |
| `request_bytes` | 512 | - | bytes | documented | memory_controller.md §3 (ARLEN[3:0]: at most 16 beats; maximum burst 512 bytes, PG310 [D]) | - | - |
| `bandwidth` | 32 | - | B/cycle | documented | memory_controller.md §4a (peak at the harness port: 32 B x 300 MHz = 9.6 GB/s [I]; 256-bit beats only, §3 [D]) | - | - |
| `latency` | 86 | - | cycles | measured | memory_controller.md §4a (group's card: 86 cycles = 287 ns round trip, fitted [M]; hbm_pricing.py: 17 bursts x 2.76 beats over one round trip = 0.545 beats/cycle) | - | card: latency histogram of a single-request stream (harness counters) |
| `in_flight` | 17 | - | count | measured | memory_controller.md §4a (outstanding on the group's card: 17 read bursts, occ_max 17 at every credit depth [M]); the origin of the 17 is open (§8 q1) | - | - |
| `residual` | 0.02 | - | fraction | measured | memory_controller.md §6 row 8 (the pricing profile keeps a 2 % residual for page/refresh effects); estimators/hbm_pricing.py axi3_hbm_pc_256 residual, fitted | - | - |

## Not modelled

- writes and read/write turnaround (sink mode is read-only; drain mode on the card is 1.24-1.59x slower than simulation, memory_controller.md §6 row 7)
- bank conflicts between streams a multiple of 16 KiB apart (4 streams lose 5.7-5.8 %, memory_controller.md §4a); use the axi3_hbm_pc_256_banks profile for locality
- refresh and ECC scrubbing beyond the fitted 2 % residual (memory_controller.md §6 row 8)

## Checklist

Harness differences to state when projecting to `u280_hbm_port` (reference spot):

| # | Topic | Harness | At the spot | Consequence for the projection | Source |
|---|---|---|---|---|---|
| 1 | Interface variant | hand-written AXI3 master, 256-bit, bursts <= 16 beats | the same port | A Vitis m_axi unit prices requests differently (profile vitis_maxi_512); this spot reproduces only the axi3_hbm_pc_256 profile. | estimators/hbm_pricing.py (two calibrated profiles); memory_controller.md §6 |
| 2 | Writes | sink mode is read-only | the card in drain mode | A unit that writes is 1.24-1.59x slower on the card than in simulation; this spot does not price writes. | memory_controller.md §6 row 7 [M] |
| 3 | Bank model | no bank model in the default preset | R(27:14) BG1(13) BA(12:11) CA(10:6) BG0(5) as deployed | Streams a multiple of 16 KiB apart lose up to 5.8 %; state the job's stream layout or use the bank-aware profile. | memory_controller.md §3, §4a, §6 row 6 [C, M] |

