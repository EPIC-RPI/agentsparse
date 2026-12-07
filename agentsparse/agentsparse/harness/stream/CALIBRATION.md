# Stream harness: U280 silicon calibration & routed cost

Companion to [`README.md`](README.md). Measured on an Alveo U280 (HBM[0], 300 MHz, XRT
2.16.204); records live in `example/results/records.jsonl` (full 60-row fidelity table:
`python -m agentsparse.harness.stream.example.fidelity`).

## 1. Deployed bitstream (`st_krnl.xclbin`)

- **Configuration:** Units `mp_passthrough` (slot 0), `st_passthrough`, `st_rle`, and the
  example starter; `IN_W = 256`, `OUT_W = 512`, `BEAT_W = 256`, HBM[0].
- **Link & timing:** Linked in **1 h 36 min (96 min)**; routed WNS `+0.011 ns`, WHS
  `+0.006 ns` at **300 MHz** ( Vivado 2023.2 OOC synthesis of the same kernel: 7,398 LUT,
  7,462 FF, WNS `+0.339 ns`).
- **Age:** built before the memory-path register stages were added to the wrapper, so its
  wrapper is the earlier memory-path RTL; a rebuilt bitstream may differ.

## 2. Card vs kernel simulation (`example/card_points.json`)

34 points (each candidate paired with `st_passthrough`; **60 `fpga` records, 100 %
bit-exact** on both drained memory / checksum and unit-side `0xC00` status-window counters),
compared against kernel `sim_rtl` (`n <= 16,384` 256-bit beats, `hbm_u280` preset):

| Point (`n = 16,384` beats unless noted) | `st_rle` card | `st_rle` sim | `st_passthrough` card | `st_passthrough` sim |
|---|---:|---:|---:|---:|
| Pass-through alone, `n = 64 / 1,024 / 16,384 / 262,144 / 1,048,576`, `sink` | — | — | 0.489 / 0.941 / 0.992 / 1.000 / 1.000 | 0.400 / 0.912 / 0.994 / — / — |
| Mean run 4, `n = 64 / 1,024 / 16,384`, `sink` | 0.478 / 0.768 / 0.799 | 0.383 / 0.747 / 0.798 | 0.305 / 0.940 / 0.996 | 0.393 / 0.915 / 0.994 |
| Mean run 4, `n = 262,144 / 1,048,576` (32 MiB), `sink` | 0.800 / 0.800 | — | 1.000 / 1.000 | — |
| Mean run 1 / 16, `sink` | 0.499 / 0.936 | 0.499 / 0.935 | 0.996 | 0.994 |
| Mean run 4, `4 / 16 / 64 / 256` frames, `sink` | 0.799 / 0.796 / 0.795 / 0.781 | 0.797 / 0.796 / 0.793 / 0.781 | 0.991–0.996 | 0.994 |
| Source pattern `0xAAAAAAAA / 0x0F0F0F0F / 0xEEEEEEEE / 0x80000001` | 0.499 / 0.445 / 0.675 / 0.062 | 0.499 / 0.445 / 0.676 / 0.062 | 0.499 / 0.499 / 0.748 / 0.062 | 0.498 / 0.499 / 0.747 / 0.062 |
| Consumer throttled `0xAAAAAAAA` (mean run 4) / `0xEEEEEEEE` (mean run 1) | **0.608** / 0.374 | 0.608 / 0.374 | 0.499 / 0.748 | 0.499 / 0.747 |
| `drain`, mean run 4, `n = 1,024 / 16,384 / 262,144` | 0.766 / 0.795 / 0.800 | 0.747 / 0.794 / — | 0.663 / 0.678 / 0.674 | 0.857 / 0.887 / — |
| `drain`, mean run 1 | 0.400 | 0.444 | 0.677 | 0.887 |

### Fidelity & findings

- **Unit-determined behaviour matches within 0.3 %:** Geometric mean `sim / card` is
  **1.000** across multi-frame runs (`0.998–1.003`), **0.999** on gapped sources, **0.999**
  on throttled consumers, and **0.998–1.003** on 16,384-beat `sink` runs (`0.983` overall
  including short 64-beat ramp jobs — never quote 64-beat jobs for steady-state speed).
- **`latency_cycles` matches within 1 cycle** across every paired point (`st_passthrough`:
  `5–6` on card vs `5` in sim; `st_rle`: `24–25` vs `24` at seed 0, `354` vs `354` on sparse
  pattern `0x80000001`).
- **`drain` mode port sharing (`sim / card = 1.122`):** One U280 HBM pseudo-channel sustains
  ~1.35 combined read+write beats/cycle and caps writes near ~0.8 beats/cycle, whereas the
  simulation write side is ideal. Measure speed in `sink` mode; use `drain` for byte-level
  output checks.

## 3. Per-instance routed cost (`asp deploy cost`, depth-5 `slot_util.tcl`)

| Instance | LUT | LUTRAM | FF |
|---|---:|---:|---:|
| `st_passthrough` (incl. 2-word × 513-bit post-packer `asp_fifo`) | 999 | 296 | 1,291 |
| `st_rle` | 452 | 0 | 1,028 |
| Example starter (copy of `st_passthrough`) | 1,121 | 296 | 1,291 |
| `st_mp_feed` per slot (reader, source, framing, width adapters) | 209–273 | 0 | 296–299 |
| `st_wrap` per slot (unit counters + checksum) | 35–36 | 0 | 451 |
| `mp_passthrough` (slot 0) | 118 | 0 | 130 |
| Wrapper (memory-path control/datapath + `st_axil_rd` 26 LUT / 34 FF) | 3,758 | 448 | 1,504 |
| **Whole kernel (`st_krnl`)** | **7,296** | **1,040** | **7,488** |
