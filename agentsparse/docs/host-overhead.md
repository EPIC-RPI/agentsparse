# Host dispatch overhead on the Alveo U280 (XRT 2.16)

Measured on an Alveo U280 (300 MHz memory-path kernel on HBM bank 0, XRT 2.16.204, Python 3.12
calling `agentsparse/harness/memory_path/host/xrt_shim.py`). Every row below reports median
latency with `[p10, p90]` in brackets after warm-up, verified with alternating golden buffer
checksums (`0` checksum mismatches across all runs).

These measurements govern how `agentsparse.runtime` (`backend="card"`) and `torch-model-injector`
drive operator units on the card: **the card checks real memory behaviour at model scale and
hardware realizability, not single-call wall-clock speed on small tensors.**

## 1. Host CPU effect on register latency

AXI-Lite register accesses traverse an `mmap`'d PCIe BAR (`strace` shows zero system calls per
read or write; `xrtBOSync` issues one `ioctl` per sync). Because CPU user-space overhead
dominates short BAR operations, register and lean-dispatch times vary by ~2× between an
uncontended CPU core ("fast mode") and a heavily loaded shared host with busy SMT siblings
("slow mode").

## 2. Process & handle open cost (fresh process per call, `n = 10`)

| Phase | Median | p10 | p90 |
|---|---:|---:|---:|
| Python interpreter start (spawn → first line) | 24.6 ms | 22.2 ms | 32.3 ms |
| Import XRT `ctypes` bindings + signature fixes | 17.9 ms | 16.9 ms | 27.3 ms |
| `xrtDeviceOpen` | 23.7 ms | 17.5 ms | 29.4 ms |
| `xrtDeviceLoadXclbin` (same UUID already loaded) | 56.1 ms | 47.7 ms | 65.0 ms |
| Open exclusive CU context | 0.33 ms | 0.28 ms | 0.50 ms |
| First register read (maps CU BAR, ~114 sysfs opens) | 1.34 ms | 1.27 ms | 2.17 ms |
| `arg_bank` probe (`xrtPLKernelOpen` fallback to `build.json`) | 12.8 ms | 10.9 ms | 17.6 ms |
| Device close | 47.0 ms | 40.9 ms | 89.6 ms |
| **Spawn → exit total** | **194 ms** | **172 ms** | **269 ms** |

Opening a session once per process costs ~0.2 s. Spawning a new process per point (`asp deploy
run` on `memory-path` and `stream`) is clean for standalone hardware sweeps because XRT retains
xclbin state across device closes, **but an operator runtime session must open device, xclbin,
and CU context once per process**.

## 3. AXI-Lite register access (`n = 2000` each)

| Operation | Loaded host ("slow mode") | Quiet core ("fast mode") |
|---|---|---|
| Shim `reg_write` | 3.17 µs `[2.99, 3.36]` | 1.54 µs `[1.49, 2.52]` |
| Shim `reg_read` | 6.31 µs `[6.04, 6.57]` | 3.37 µs `[3.30, 4.71]` |
| Raw `xclRegWrite`, cached handle | 1.64 µs `[1.53, 1.76]` | 0.86 µs `[0.84, 0.94]` |
| Raw `xclRegRead`, cached handle | 4.48 µs `[4.29, 4.68]` | 2.56 µs `[2.51, 3.74]` |
| `xrtDeviceToXclDevice` handle lookup alone | 0.67 µs `[0.60, 0.75]` | 0.28 µs `[0.27, 0.30]` |

Reads cost roughly twice writes because PCIe reads are non-posted round trips. Caching the
underlying `xclDeviceHandle` saves 0.3–0.7 µs on every register touch.

## 4. Buffer allocation, free, and host↔card DMA sync

### Buffer allocation and free (HBM bank 0)

| Buffer size | `xrtBOAlloc` | `xrtBOFree` |
|---|---:|---:|
| 64 B – 64 KiB | 19.1–19.9 µs `[18.5, 21.0]` | 8.1–8.4 µs |
| 1 MiB | 361–363 µs `[353, 423]` | 82–86 µs |
| 4 MiB | 979–994 µs `[885, 1448]` | 180–187 µs |
| 16 MiB | 2.0–2.4 ms `[1.9, 2.9]` | 222–238 µs |
| 64 MiB | 10.3–12.0 ms `[9.5, 14.3]` | 449–451 µs |

Above 64 KiB, **allocating a buffer costs roughly twice as much as DMA-syncing its contents**
(10.3 ms alloc vs 5.4 ms sync at 64 MiB). Even a 64 B buffer pays ~30 µs for `alloc + address +
free`.

### Host↔card DMA sync (`xrtBOSync`, loaded host)

| Payload | `sync_to_device` | `sync_from_device` |
|---|---:|---:|
| 64 B | 19.0 µs `[18.3, 20.6]` | 17.9–18.1 µs `[17.4, 20.4]` |
| 4 KiB | 15.5–18.6 µs | 15.3–17.3 µs |
| 64 KiB | 24.5–25.1 µs | 23.2–24.2 µs |
| 1 MiB | 114–116 µs | 109–111 µs |
| 4 MiB | 370–392 µs | 354–375 µs |
| 16 MiB | 1389–1402 µs | 1310–1313 µs |
| 64 MiB | 5436–5461 µs `[5417, 5721]` | 5134–5149 µs |

- **Sustained PCIe DMA bandwidth:** **12.4 GB/s** host→card, **13.1 GB/s** card→host (4–64 MiB fit).
- **Fixed `ioctl` cost per sync:** **18–19 µs** regardless of size below ~4 KiB.
- **Fit within 10 % (64 B to 64 MiB):** `t_sync ≈ 19 µs + bytes / 12.4 GB/s`.
- **Single-direction break-even:** Wire transfer equals fixed sync overhead at **~230 KB**.
- **Mapped buffers vs Python `bytes`:** Copying 64 MiB through Python `bytes` (`xrtBORead` /
  `xrtBOWrite`) takes 61 ms read / 26 ms write (~1.1 GB/s host copy), slower than PCIe DMA
  itself. Always pack into `xrtBOMap` views with NumPy in place.

## 5. Steady-state dispatch floor & polling (`n = 500..2000`)

| Dispatch path (resident buffers) | Quiet core | Loaded host |
|---|---:|---:|
| **Lean** (changed config words + `START` + busy-poll `STATUS` + 64-bit result) | **15.2–15.4 µs** (~60 k/s) | **24.1–31.1 µs** |
| **Full counter readback** (11 writes + `START` + busy-poll + 22 counter/checksum reads) | 93.7–98.3 µs | 146–181 µs |

- **Never sleep-poll short kernels:** `time.sleep(1e-4)` actually sleeps **~156 µs** on Linux,
  rounding every sub-150 µs kernel call up to multiples of ~156 µs. Busy-polling adds ~6 µs over
  hardware `busy_cycles`.
- **Read counters on demand, not per op:** Reading 22–42 counter registers at 3–6 µs each adds
  70–140+ µs per call. `agentsparse.runtime` reads only `STATUS` and `RESULT` per call and reads
  the full counter bank only when `session.counters()` is requested.

## 6. Design rules & break-even payloads for card-backed operators

To keep host and PCIe overhead below 10 % of a call:

1. **One persistent session per process** (~0.2 s open amortized across the run).
2. **Zero per-call parsing, allocation, or free:** cache specifications; keep weights resident
   in HBM (`session.place(...)` once); pool and grow activation staging BOs.
3. **Pack into mapped BOs (`xrtBOMap`)** and sync only the byte slice used by the call.
4. **Busy-poll `STATUS`** and write only CSR words that changed since the previous call.
5. **Batch frames per call:**
   - With **resident operands** (lean dispatch floor 15–31 µs), kernel execution needs **≥ 140–280 µs**
     per call for host overhead to fall under 10 %.
   - With **input + output DMA syncs** every call (~52–68 µs fixed floor), a call needs
     **≥ 0.5–0.6 ms** of work (or **~6–8 MB** transferred at 12.4 GB/s; transfer equals fixed
     call overhead at **0.65–0.85 MB**). Small single-token calls must batch multiple frames per
     dispatch (`frames_per_call`).

## 7. XRT runtime pitfalls encoded in the wrappers

- **`AP_CTRL_NONE` / `user_managed` kernels and `xrtPLKernelOpen`:** Calling `xrtPLKernelOpen`
  to query HBM bank assignment prints an XRT `ERROR: AP_CTRL_NONE is only supported by XRT
  native API xrt::ip` message and costs ~12.8 ms before falling back to `build.json` /
  `xclbinutil`. That line in standalone `run_point.py` stderr is benign fallback noise;
  `agentsparse.runtime` reads bank connectivity via `xclbinutil` instead.
- **Cached device handle:** `xrt_shim` re-derives `xrtDeviceToXclDevice` on standalone calls;
  `runtime/card.py` binds `xclRegRead`, `xclRegWrite`, and `xrtBOSync` `ctypes` prototypes once
  and caches the device handle.
