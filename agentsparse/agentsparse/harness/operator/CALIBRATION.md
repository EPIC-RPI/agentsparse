# Operator harness: U280 bitstreams, TinyLlama card runs & `fastsim` rates

Companion to [`README.md`](README.md). Records live in `example/results/records.jsonl`,
`units/topk_matvec/results/records.jsonl`, and `torch-model-injector/docs/results/opinj-tinyllama/`.

## 1. Bitstream progression & 300 MHz timing closure

| Bitstream | Units included | Clock & routed slack | Notes |
|---|---|---|---|
| **Bitstream 1 (`opk`, `"OPS1"`)** | `op_passthrough`, `op_dense_small` | **300 MHz met** (`WNS +0.012 ns`, 94 min link) | OOC route: 7,074 LUT, 6,084 FF, 0 BRAM, 0 DSP, `WNS +0.397 ns` (`0.385 ns` shell margin). 3,000 card calls / 134,882 frames, 0 mismatches |
| **Bitstream 2 (`opk2`, `"OPS1"`)** | `+ op_topk_matvec` | Scaled to **281.1 MHz** (`WNS -0.224 ns` at 300 MHz) | Critical path inside `op_topk_matvec`'s `u_scan` 10-level compare into clock enable (OOC route had `+0.129 ns`, illustrating the `+0.35 ns` OOC margin rule) |
| **Bitstream 3 (`opk3`, `"OPS2"`)** | `op_passthrough`, `op_dense_small`, `op_topk_matvec` + `res_active_cycles` | **300 MHz met** | Pipelined `u_scan` + `mp_counters` operand gating + registered `op_checksum` & `op_control`: OOC post-route **12,266 LUT, 10,793 FF, 16.5 BRAM, 0 DSP**, `WNS +0.521 ns` at 300 MHz (`+0.227 ns` at 350 MHz) |
| **Engine study (a sparse-attention unit's link)** | `op_passthrough`, `op_dense_small`, the study's `op_spa` (~102k LUT) | Scaled to **143 MHz** (`WNS -3.657 ns` at 300 MHz, 88,558 failing endpoints) | OOC `+0.165 ns` at 300 MHz: the link took 3.8 ns. Worst paths inside the unit (plane-buffer reads, 6.2 of 7.2 ns route), read with `asp synth explain --from-link` on the routed checkpoint |

**Out-of-context slack is no bound.** The links above lost 0.35 to 0.47 ns of the
out-of-context slack for kernels of 2k to 12k LUT and 3.8 ns for a 102k-LUT unit: the loss
grows with the unit, and `asp synth` says so for an operator study instead of applying a
fixed margin.

**The shell's I/O timing at a unit's ports** (the 100 worst setup paths through `op_spa`'s
input and output pins in that engine study's routed checkpoint, `report_timing -through`): a
unit's inputs come from LUTRAM FIFO reads (`u_res_port`'s response FIFO: read-pointer
register, RAMD, `op_unit_select`) and arrive a median 1.5 ns (worst 2.9 ns) after the clock
edge; its outputs go into LUTRAM writes (`u_out_port`'s drain buffer) and need a median
2.2 ns (worst 2.7 ns) of the period. Both include the link's routing of a 100k-LUT unit.
`asp synth --shell-io` puts the medians on the ports (`set_input_delay` /
`set_output_delay`; `flow.rtl.SHELL_IO`); with `--impl` it is the closest estimate before a
link. A combinational path from an input port to an output port gets both delays (3.7 ns:
it cannot meet 300 MHz); `topk_matvec`'s `act_rd_data -> col_req` is one (WNS -1.387 ns
with `--shell-io`, out-of-context synthesis). The kernel's own boundary to the platform, for comparison: inputs from registers
(median 0.08 ns outside), outputs a median 2.4 ns into the HBM interconnect.

## 2. Full-model TinyLlama card verification at 300 MHz (`op_topk_matvec`)

Evaluated through `torch-model-injector` (`wikitext --limit 8 --max-length 2048`, all 22
`mlp.down_proj` layers = `253.8 MB` int8 weights placed round-robin across `HBM[4..7]`,
`1,070,080` input vectors of length `5632`, `2048` int32 outputs per vector =
**2,191,523,840 output words per run**):

| Operating point | Perplexity (`card == golden`) (bitstream 3, 300 MHz) | Words checked (`check: "full"`) (bitstream 3) | Mismatches | Card kernel time (s) (bitstream 3, 300 MHz) | Card cycles / frame (50-frame capture, **bitstream 2, 281 MHz**) | Formula (`86`-cyc RT) | `fastsim` (`hbm_u280_banks2`) | Resident beats / cycle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `K = 704` | `26.283625239371993` | `2,191,523,840` | **0** | 162.0 s | 45,524 | 45,408 | 45,541 | 0.990 |
| `K = 1408` | `17.34770805125071` | `2,191,523,840` | **0** | 322.8 s | 90,581 | 90,464 | 90,591 | 0.995 |
| `DENSE` (`K = 5632`) | `14.831242589214561` | `2,191,523,840` | **0** | 1,287.0 s | 360,835 | 360,800 | 360,813 | 0.999 |

- **Every-frame golden verification (`check: "full"`):** Every single output word of all
  `1,070,080` frames across all 22 layers matched the in-process GPU golden model bit for bit
  (`0` of `2.19B` words differing at each of the three points; verified able to catch a
  planted single-LSB error on the fake-card loopback even when bf16 perplexity did not move).
- **Dispatch amortisation (`K = 704`, bitstream 2):** Host + DMA transfer share drops from
  33 % at 1 frame/call (`295 µs` total, `189 µs` kernel) to 9.5 % at 8 frames (`1,473 µs`)
  and **2.9 %** at 50 frames (`8,385 µs` total, `8,133 µs` kernel); at `frames_per_call =
  2048` in TinyLlama, PCIe transfer + host time is `~2.8 s` out of `164.8 s` (< 2 %).
- **Steady-state dispatch floor (`op_passthrough`, 32 B):** `11.3 µs` (`[11.0, 14.4]`) with
  card-resident operands/outputs on a quiet core (`22.1 µs` under heavy host CPU load), and
  `59.7 µs` with host-in / host-out DMA syncs (`docs/host-overhead.md`).

## 3. `sim` vs `fastsim` simulation throughput (`op_topk_matvec`, 5632 × 2048)

Measured on the 64-core workstation under concurrent load (`load ~46–52`), comparing cocotb
`sim` against the compiled C++ `fastsim` backend (`fastsim/harness.cpp`, exact cycle and
21-counter parity with `sim`):

| Backend | Workload | Simulated cycles | Wall time (s) | Cycles / s |
|---|---|---:|---:|---:|
| `sim`, protocol monitors on | `K = 704` (3 frames) / `DENSE` (1 frame) | 142 k / 361 k | 74.6 / 181.2 | 1.9 k / 2.0 k |
| `sim`, monitors off | `K = 704` (3 frames) / `DENSE` (1 frame) | 142 k / 361 k | 26.7 / 77.3 | 5.3 k / 4.7 k |
| `fastsim`, `checked=True` | `K = 704 / 1408 / DENSE` (50 frames, sim / whole `call`) | 2.28 M / 4.53 M / 18.0 M | 4.1–4.8 / 9.0–9.9 / 51.2–52.6 | **478–550 k / 458–501 k / 343–353 k** |
| `fastsim`, `checked=False` | `K = 704 / 1408 / DENSE` (50 frames, sim / whole `call`) | 2.28 M / 4.53 M / 18.0 M | 4.0–4.7 / 9.3–10.1 / 34.4–35.8 | **481–568 k / 449–487 k / 503–524 k** |

Multi-process scaling (`K = 704`, 8 frames/call, `checked=False`): `fastsim.simulate_many`
scales from `0.45 M cyc/s` (1 proc) → `1.64 M` (4 procs) → `3.23 M` (8 procs) → **`5.29 M
cyc/s`** (16 procs, 11.7× speedup); `sess.call_many` reaches `2.03 M cyc/s` at 8 frames/call
(bounded by serial Python golden-check and weight-image preparation; larger `frames_per_call`
raises the ceiling).

## 4. Many masters and DDR on the card (`op_rd_probe` x 32, bitstream `probe32`, 2026-11-24)

Kernel: 32 plain readers (`op_rd_probe`) as one engine array, 28 on `HBM[4..31]`, two on
`DDR[0]`, two on `DDR[1]`, the shell's three masters on `HBM[0:3]` (`--engines
op_rd_probe=32 --bind in=HBM[0:3] ...`); linked at 300 MHz (WNS +0.005 ns, 1,419,548
endpoints, link 3 h 44 min). Each reader read 64 MiB of its own channel per call; every
call was bit-exact against the golden (XOR of the beats read). Beats per active cycle per
reader (the engine's counters), the call's busy cycles agreeing with the wall clock:

| | 16-beat sequential | 512 B scattered | 4-beat | 1-beat |
|---|---|---|---|---|
| one HBM pseudo-channel | 1.000 | 1.000 | 0.923 | 0.266 |
| 1, 2, 4, 8, 16, 24, 28 HBM readers, one per channel | 1.000 each (268.8 GB/s for 28) | 1.000 each | | |
| one reader alone on a DDR bank | 1.000 | 1.000 | 0.931 | 0.226 |
| two readers on one DDR bank | 0.938 / 0.882 (18.0 GB/s) | 16.8 GB/s | 0.309 each | 0.135 each |
| one reader on each DDR bank | 1.000 each | 1.000 each | 0.931 | 0.226 |
| two readers on each DDR bank | 21.9 GB/s for the four (`DDR[1]`'s pair slower) | 21.7 GB/s | 11.9 GB/s | 3.2 GB/s |

Bursts in flight at most: 17 on HBM, 19 on DDR. What the fastsim models give for one
reader (1 MiB): HBM (`hbm_u280_banks2`) 0.997 / 0.997 / 0.896 / 0.246, DDR
(`memory_plan.DDR_U280`, fitted here: latency 76, 19 outstanding) 0.997 / 0.997 / 0.872 /
0.230. Channels are independent on the card up to 28 readers, as fastsim assumes. Numbers and
scripts: the card session's scratch directory (not published).

**A DDR bank shared by several masters** (2026-11-24, `memory_plan.DDR_SHARE`,
`memory_plan.share_model`, `hwtools/sim.py::SharedBank`, its C++ twin in
`fastsim/harness.cpp`): masters bound to one bank share one server; a burst is served once
it is ready and the bank is free and holds the bank `beat` cycles a beat, plus
min(`switch`, `turn_beat` x beats) cycles when the bank last served another master, and
`floor` cycles at least. A master alone on a bank never gets one (its model is `DDR_U280`
alone, so every number above for one master per bank is unchanged by construction).
fastsim, two `op_rd_probe` engines on one bank, 512 KiB each, per-reader beats per active
cycle:

| | card | first fit (beat 0.194, switch 5.69) | refit |
|---|---|---|---|
| DDR[0], 16-beat sequential | 0.938 / 0.882 (mean 0.910) | 0.907 (-0.3 %) | 0.907 (-0.3 %) |
| DDR[0], 4-beat | 0.309 | 0.308 (-0.3 %) | 0.308 (-0.3 %) |
| DDR[0], 1-beat | 0.135 | 0.085 (-37 %) | 0.135 (0.0 %) |
| DDR[0], 512 B scattered (held out) | 0.877 / 0.938 (mean 0.907) | 0.907 | 0.907 (0.0 %) |
| DDR[1], 16-beat sequential | 0.571 / 0.565 (mean 0.568) | 0.907 | 0.567 (-0.2 %) |
| DDR[1], 4-beat | 0.311 | 0.308 | 0.311 (0.0 %) |
| DDR[1], 1-beat | 0.084 | 0.085 | 0.084 (-0.3 %) |
| DDR[1], 512 B scattered (held out) | 0.565 | 0.907 | 0.567 (+0.4 %) |

Refit constants: DDR[0] beat 0.194, switch 5.69, turn_beat 3.48, floor 0 (the 16- and
4-beat points fix beat and switch as before; turn_beat, which leaves a turn of 4 or more
beats at `switch`, is fitted on the 1-beat point alone); DDR[1] beat 0.655, switch 3.8,
no turn cap, floor 5.95. Three constants per bank on three points per bank: the form
interpolates the card, it does not predict it, and the held-out scattered rows are
16-beat bursts too (a weak check). The 1-beat rows say the first form's cost, linear in a
burst's beats, overprices a turn between short bursts on DDR[0] (the controller likely
groups several of one master's short bursts per turn, which an acceptance-order model
cannot show) and underprices every burst on DDR[1].

**Two loaded banks** (the `ddr_all4` and `all32` rows, two readers on each bank at once).
The aggregate of 21.9 GB/s is the call's beats over its busy time, which the slower pair
sets: DDR[0]'s pair read 0.875 / 0.938 per reader beside DDR[1]'s load, the same as alone
(0.882 / 0.938, the two values of its bimodal repetitions), and finished at 2.24 to 2.40 M
cycles; DDR[1]'s pair took 3.67 to 3.71 M (0.565 / 0.571 at 16 beats, 0.311 at 4, 0.084 at
1). So DDR[0] is not slowed by DDR[1]'s load. Whether DDR[1]'s pair is slow of itself or
because DDR[0] was loaded is not in the data: DDR[1]'s pair was never measured alone (one
reader on DDR[1] alone reads 1.000 / 0.931 / 0.226, as on DDR[0]). One explanation is ruled
out: a path both banks share at a fixed rate, in beats or in bursts. At one beat per burst
one reader per bank ran unslowed at 0.45 bursts (and beats) a cycle together (`ddr_both`,
0.226 each), while in `ddr_all4` DDR[1]'s pair was slowed with at most 0.44 a cycle on
both banks together while DDR[0]'s pair ran (0.27 for DDR[0]'s, at most DDR[1]'s average
0.17), whatever DDR[1]'s pair did after DDR[0]'s finished. The model takes the banks as independent (true
for DDR[0] on the card) and gives DDR[1] the constants of its pair as measured beside
DDR[0]'s, so fastsim's `ddr_all4` equals the card's (0.910 / 0.909 / 0.567 / 0.567 at 16
beats) by construction, and two readers on DDR[1] alone are modelled as slow as that,
which is the open question. The card run that settles it (two readers on DDR[1] alone,
each pattern, beside `ddr0_two` and `ddr_all4` again):
a probe script in the session's scratch directory (not published; not run). cocotb and fastsim
give the same counters (`tests/test_operator_ddr_share.py`). The fit script, its grids and an
earlier two-constant fit are in the same scratch directory (not published).
