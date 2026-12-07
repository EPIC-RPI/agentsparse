# Memory-path harness: U280 silicon calibration & sweeps

Companion to [`README.md`](README.md). Every hardware figure below was measured on an Alveo
U280 (`xilinx_u280_gen3x16_xdma_1_202211_1`, HBM[0], 300 MHz, XRT 2.16.204) and recorded in
`example/results/records.jsonl` or `slices/results/records.jsonl`. Every card run was
verified bit-exact (byte-for-byte in `drain` mode, order-sensitive checksum + exact counters
in `sink` mode).

## 1. Deployed bitstreams & timing-closure history

1. **256-bit single-beat consumer (`mp_krnl`, the first bitstream):** Units `mp_passthrough`,
   `mp_index_gather`; 256-bit beats, 16-beat bursts, HBM[0]; routed WNS `+0.016 ns` at
   300 MHz (OOC route: 1,884 LUT, 1,784 FF, WNS `+0.488 ns`, showing a `0.472 ns` shell
   integration margin). Routed kernel: 1,903 LUT (504 LUTRAM), 1,785 FF, 1 URAM (side table),
   0 BRAM, 0 DSP (`mp_passthrough`: 72 LUT / 130 FF; `mp_index_gather`: 218 LUT / 245 FF).
2. **512-bit consumer (`OUT_BEATS = 2`):** Linked in **88 minutes**, routed
   WNS `+0.014 ns` at 300 MHz; units `mp_passthrough`, `mp_index_gather`, `mp_zip2`, `mp_dup`.
3. **ASAP7-clean timing-fix bitstream (`mpw2/mp_krnl.xclbin`):** Same four
   units at `OUT_BEATS = 2`, linked in **90 minutes**, routed WNS `+0.007 ns` at 300 MHz.
   Splits `mp_index_prefetch`'s 64-bit block-address add into two 32-bit stages and registers
   `mp_counters` inputs ahead of its 64-bit adders (raising `mp_index_gather` ASAP7 post-route
   SS slack from `-456.8 ps` to `+172.7 ps` at 300 MHz, and `mp_control` post-route SS from
   `+61.1 ps` to `+335.2 ps`). Across 99 card points, 97 match the earlier bitstream within
   1 % (mean $|\Delta| = 0.18\%$).

### Per-instance routed cost (`OUT_BEATS = 2`, `asp deploy cost`, ~3 min)

| Instance | LUT | LUTRAM | FF | BRAM | URAM |
|---|---:|---:|---:|---:|---:|
| `mp_passthrough` (incl. 256→512 packer) | 386 | 0 | 904 | 0 | 0 |
| `mp_index_gather` | 475 | 56 | 1,019 | 0 | 0 |
| `mp_zip2` (4 × 128 × 256-bit gather FIFOs) | 3,716 | 2,368 | 1,235 | 0 | 0 |
| `mp_dup` | 131 | 0 | 130 | 0 | 0 |
| Wrapper (control, datapath, select) | 3,024 | 448 | 1,429 | 0 | 1 |
| **Whole kernel** | **7,732** | **2,872** | **4,717** | **0** | **1** |

## 2. Single-stream gather & consumer modes

Port efficiency (`beats_delivered / busy_cycles`) on U280 (`fpga`), paired against
`mp_passthrough` (`baseline`) and compared with `sim_rtl` and `model` under default
`hbm_u280_banks2` (and unbanked `hbm_u280` in parentheses):

| Point (`sink` unless noted) | Card | Baseline | Ratio | `sim_rtl` | `model` |
|---|---:|---:|---:|---|---|
| Pass-through, 32 MiB / 2 MiB | 1.000 / 0.998 | — | — | — / 0.999 (0.999) | — / 1.000 (0.980) |
| Index gather, contiguous 4-beat (coalesced to 16) | 0.996 | 0.996 | 1.00 | 0.994 (0.994) | 1.000 (0.980) |
| Index gather, scattered 4-beat, seeds 1/2/3 | 0.689 / 0.687 / 0.692 | 0.996 | 0.69 | 0.685 / 0.684 / 0.682 (0.708) | 0.691 (0.775) |
| Index gather, stride-2, 4-beat | 0.873 | 0.996 | 0.88 | 0.868 (0.708) | 0.873 (0.775) |
| Index gather, adjacent runs, uncoalesced / coalesced | 0.890 / 0.990 | 0.996 / 0.991 | 0.89 / 1.00 | 0.867 (0.708) / 0.994 | 0.873 (0.775) / 1.000 |
| Index gather, scattered 1-beat / 16-beat | 0.207 / 0.998 | 0.986 / 0.999 | 0.21 / 1.00 | 0.179 (0.184) / 0.999 | 0.174 (0.194) / 1.000 |
| Throttled (`0xAAAAAAAA`), scattered 4-beat | 0.492 | 0.496 | 0.99 | 0.494 (0.494) | — |
| `drain` mode (2 MiB pass-through / scattered 4-beat) | 0.676 / 0.450 | — | — | 0.885 / 0.685 | — |

Card `occ_max` hits `17` on every full-credit run (`17 * 4 / 86 = 0.79` ceiling, `0.69`
measured on scattered 4-beat). In `drain` mode, write-back shares the HBM pseudo-channel,
making simulation 1.24–1.59× optimistic — measure throughput in `sink` mode.

## 3. Locality & single-stream bank strides (`points_locality.json`)

- **Intra-16 KiB locality (+23–36 %):** 4-beat gathers staying inside a 16 KiB window achieve
  `0.85–0.93` vs `0.68–0.69` scattered across ≥512 KiB. One HBM2 pseudo-channel has 16 banks
  of 1 KiB pages (`row | bank | column`), so 16 KiB spans one row across all 16 banks.
- **16 KiB bank-stride serialization:** Strides that are multiples of `16 KiB` hammer a single
  bank (`0.251` at 4-beat, `0.063` at 1-beat; `8 KiB` hits two banks at `0.502`). Unbanked
  `hbm_u280` over-predicts by 2.8–3.1×; `hbm_u280_banks` / `hbm_u280_banks2` match within
  1.2 %.
- **Length-dependent bank busy (`hbm_u280_banks2`):** Single-bank row-change service takes
  `15.9` cycles at 1–4 beats, `16.7` at 8 beats, and `22.3` at 16 beats (`max(16, 11.3 + 2/3
  * beats)`, where `2/3 = 9.6 / 14.4 GB/s`).
- **Residual single-beat pessimism:** Scattered 1-beat reads complete faster on the card (`78`
  cycles) than 2–4 beat reads (`91–94`), leaving `hbm_u280_banks2` ~13 % pessimistic on pure
  1-beat traffic (`sim / card = 0.865`).

## 4. Multi-stream spacing & gather credit sizing (`points_wide_card.json`, `points_banks_card.json`)

### Stream base-address spacing

| Configuration (`mp_zip2` or multi-region gather, 16-beat bursts) | Card | `sim_rtl` (`banks2`) |
|---|---:|---:|
| 2 streams, regions `1 MiB` apart (same bank) / `+ 4 KiB` (different bank) | 0.989 / 0.998 | 0.997 / 0.997 |
| 4 streams, regions `1 MiB` apart (same bank) / `+ 1 KiB` / `+ 4 KiB` | **0.943** / 0.999 / 0.999 | 0.998 / 0.998 / 0.998 |
| `K` regions on one bank, `K = 2 / 3 / 4 / 8` (1 burst/turn) | 0.987 / 0.968 / 0.947 / **0.864** | 0.997–0.998 |
| 4 regions on one bank, 2 or 4 consecutive 16-beat bursts/turn | 0.998 / 0.999 | 0.998 |

Same-bank interleaving gives identical throughput on one AXI ID (`mp_index_gather`) and
multi-ID (`mp_zip2`), confirming that the U280 HBM controller serves arrivals without
cross-ID bank-collision avoidance.

**Placement rule (for study authors).** Start the regions of concurrent streams on
different banks: offset each region by at least 1 KiB modulo 16 KiB (a 4 KiB page per
region; 1 KiB suffices at 16 beats but not for 4-beat requests, 2 KiB was not measured).
If regions must be aligned (matrix rows of a multiple of 16 KiB), let each stream take at
least two consecutive 16-beat requests (one 1 KiB bank page) per turn. Otherwise expect
1-14 % with full credits and up to 13 % more at small credits, which no simulation shows.
Credit sizing (below) assumes regions off the bank; on one bank no credit recovers the loss
at 4 streams (0.947 at 96 beats and at the full 128), so fix the placement first, then size
the credit.

### Per-stream gather credit sweep (`mp_zip2`, regions off the bank period)

| Streams × credit (beats) | Card `port_eff` | `sim_rtl` (`banks`) | Loaded RT (`occ_sum / reqs`, card) | Max reqs in flight |
|---|---:|---:|---:|---:|
| `2 × 16 / 32 / 48 / 64` | 0.334 / 0.656 / 0.927 / 0.955 | 0.271 / 0.535 / 0.784 / 0.991 | 81 / 84 / 90 / 120 cyc | 2 / 4 / 6 / 8 |
| `2 × 96 / 128` | **0.998 / 0.998** | 0.997 / 0.997 | 178 / 242 cyc | 12 / 16 |
| `4 × 16 / 32 / 48` | 0.438 / 0.874 / 0.983 | 0.382 / 0.752 / 0.918 | 101 / 101 / 150 cyc | 4 / 8 / 12 |
| `4 × 64 / 96 / 128` | **0.999 / 0.999 / 0.999** | 0.967 / 0.995 / 0.998 | 210 / 261 / 261 cyc | 16 / 17 / 17 |

### Overall held-out fidelity summary (`bank_fit --records`)

| Point set | `hbm_u280` | `hbm_u280_banks` | `hbm_u280_banks2` |
|---|---:|---:|---:|
| Bank sweep (`n = 53`) | 0.237 (worst 2.91) | 0.072 (worst 0.59) | **0.065** (worst 0.59) |
| Earlier sink points (`n = 61`) | 0.150 | **0.025** | **0.025** |
| **All held-out sink points (`n = 114`)** | **0.191** | **0.047** | **0.043** |

*(Analytical `hbm_pricing` mean $|\text{error}|$ over `n = 81` single-list held-out points:
`axi3_hbm_pc_256_banks2` **0.077**, `axi3_hbm_pc_256_banks` 0.082, `axi3_hbm_pc_256` 0.278.)*

## 5. Precision-sliced pages (`slices/`)

`slices/` (`slices/jobs.py`, `slices/run.py`, 733 bit-exact card specs across `contig`,
`regions`, `regions_skew`, `rowtile`, and `contig_pad`) evaluates paged caches stored as 4
equal precision slices read `1..4` slices deep:

- With full 512 B bursts per slice, single-stream efficiency reaches `0.970–0.996` across all
  layouts.
- Concurrent streams reading 16 KiB `contig` pages (aligned to the 16 KiB bank period) drop
  to `0.936–0.945` (4 streams) and `0.851–0.862` (8 streams); inserting a 1 KiB bank-page pad
  (`contig_pad`) restores `0.992–0.995`.
- Sub-burst slices (`128 B`, `256 B`) lose 2–50 % of port bandwidth (simulation over-predicts
  by up to 15 %).
