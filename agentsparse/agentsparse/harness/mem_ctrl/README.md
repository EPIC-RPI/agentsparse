# mem-ctrl harness: a model memory controller

**A model controller of ours, not the vendor controller.** The site card's HBM
controller is hard IP: a unit "in the memory controller" (a selection unit before the
scheduler, a precision-scaling unit on the read path) can be measured there only at the
AXI port. This harness is a readable controller for one DRAM channel, in RTL to the
hardware-style contract, simulated against a Python DRAM device model whose timing
checker fails the run on any violated constraint, with two **slots** where a unit sits
inside the controller. Its scheduler is **pipelined**: it picks a cycle ahead on predicted
timing and issues on the state of the issue cycle. It closes its 900 MHz command clock in
ASAP7 **pre-layout at TT** up to a 64-entry window; **post-route it does not** (590 MHz
at TT, 445-465 MHz at SS, depth 64), and on the FPGA it closes 300 MHz only up to a
32-entry window (*Cost*). Its design follows Ramulator 2.1 (what a controller does: front
end, address map, request buffer, FR-FCFS, bank/bank-group/channel timing, all-bank
refresh, in-order return) and open controllers (LiteDRAM, UberDDR3) for the hardware
shape; Ramulator and the others were read, never built, run or copied (Ramulator 2.x is
MIT-licensed; every module cites what it follows). Simulation and cost only: no bitstream,
no card. The claim is **trends** against the card, not absolute agreement.

```
asp new my_unit --flavor rtl --harness mem-ctrl   # a study whose unit sits in the controller
asp -C my_unit harness init                        # a read-slot unit to start from (copy of mc_rd_mask)
asp -C my_unit regress --through sim_rtl           # golden test, lint, the unit's testbench
asp -C my_unit harness sim [--set SCHED=fcfs --set QUEUE_DEPTH=64 --set TIMING=hbm3_r21]
asp -C my_unit results vs-baseline --metric lat_mean
```

`harness sim` runs every point twice at the same params: with the study's unit in the read
slot (`candidate`) and with the pass-through `mc_rd_pass` (`baseline`), behind the
memory-path unit the point names (`mp_passthrough`, `mp_index_gather`, `mp_zip2`, ...),
records at tier `sim_rtl`, harness `mem-ctrl`. A points file is a JSON list of `{"unit",
"point", "job_ref", "slot_cfg", "port"}` (`port: "u280"`: the consumer takes a beat every
third cycle, the card's 300 MHz port at a 900 MHz memory clock). In Python:
`sim/run.py::simulate` (units in front) and `sim/run.py::random_traffic` (the controller
alone). Module map and the design source of every module: `walkthrough.md`.

## Interface

| Side | Signals | Notes |
|---|---|---|
| user | `req_valid/ready`, `req_addr`, `req_beats`, `req_tag`; `rsp_valid/ready`, `rsp_data`, `rsp_tag`, `rsp_last` | exactly the memory-path interface and widths, so a memory-path unit runs unchanged in front (`rtl/mc_sim_top.sv`); one beat = one DRAM transaction (32 B HBM, 64 B DDR5: `BEAT_W` follows the timing set); a request never crosses a 4 KiB page (the memory-path rule); responses return in arrival order across all tags (stricter than per tag, as the U280 port) |
| DRAM | `row_valid`, `row_cmd` (ACT, PRE, PREA, REF), `row_bank`, `row_addr`; `col_valid` (RD), `col_bank`, `col_addr`; `dram_valid`, `dram_data` | one row and one column command per cycle on HBM (`dual_cmd`), one command on DDR5; read data `CL + BL` cycles after the RD, never back-pressured |
| slots | `slot_cfg` | static per job, to both slots |
| events | `cmd_ev` (bits `EV_*`), `col_first`, `row_first`, `occ` | what the harness's counters (`mc_counters`, outside the controller) count |

Parameters (`model/config.py`): `TIMING`, `ADDR_MAP` (`u280`, `rbc`), `SCHED` (`frfcfs`,
`fcfs`), `QUEUE_DEPTH` (the scheduler's window), `RETURN_DEPTH` (the return buffer, >=
the window; 0 = equal), `REFRESH`, `MAX_BURST`, `TAG_W`, `RD_SLOT`, `REQ_SLOT`, `UNIT` (the
memory-path unit in front, simulation), and, simulation only, `PORT_LIMIT` / `PORT_DELAY`
(`rtl/mc_port.sv`: the card's 17-request limit and platform delay in front; off by
default).

## The pipelined scheduler

Two stages, as a RISC-V core separates issue from execute:

- **Stage P** (`mc_sched`) picks next cycle's RD (the oldest waiting entry whose row is
  open) and row command (the oldest that needs an ACT or a PRE), each only if it **will**
  be legal next cycle, and registers them. Legality next cycle comes from every timing
  counter's `ok_next` (`mc_timer`): "satisfied next cycle if the commands issuing now do
  issue". The facts it reads are registered: per-entry hit bits maintained incrementally
  (`mc_hits`), the guards' facts a cycle old (`mc_policy`), the age order as a register
  (`mc_queue`).
- **Stage I** (`mc_cmd`) checks the registered picks against the state of that cycle and
  puts them on the buses (refresh first; a row command never on the RD's bank; one bus:
  the RD wins).

**Decision latency:** 1 cycle for FR-FCFS, 2 for FCFS (it may only serve the oldest
entry, which `mc_policy` knows a cycle late). An idle read takes 3 + DRAM + 4 cycles
(`model/latency.py`), +1 under FCFS.

**No timing violation, by construction.** The predictions are exact when the pending
commands issue and pessimistic when one does not (a pending row pick is predicted as
"ACT or PRE on its bank"; an ACT may be pending whenever a row pick is), so a pick is
legal in the cycle it issues. Stage I's check is the proof obligation made visible:
`sched_drops` counts the picks it finds illegal, and every random-traffic run requires
zero, beside the device model's own timing checker.

**No starvation.** The oldest waiting request stays the oldest until its RD issues; the
two guards (no PRE to a bank some waiting entry hits unless the oldest asks; no RD to the
bank the oldest waits to precharge) reach the picks within two cycles; each step of its
service (close, reopen, RD) is won by the oldest entry whenever it is legal, lost at most
every other cycle on one command bus; one refresh may come between.
`model/sched.py::oldest_wait_bound` adds these up (independent of the queue depth: 553
cycles for `hbm2_u280`, 1,533 for DDR5); `sim/test_mc_top.py` measures the longest time
any request is the oldest waiting one and asserts it is within the bound.

## Slots

| Slot | Sits | Sees | May | May not | Budget |
|---|---|---|---|---|---|
| request (`REQ_SLOT`, baseline `mc_req_pass`, unit `mc_req_dedup`) | between the front end and the queue | every transaction (address, tag, last) in arrival order; queue occupancy; `slot_cfg` | stall; change the address fetched; mark a transaction `reuse` (it takes a queue entry but is not fetched; the return buffer repeats the beat returned just before it) | drop, add or reorder transactions (the user's beat counts and order are function; reordering for the DRAM is the scheduler's job) | its latency adds to every request (combinational in both built-in modules) |
| read (`RD_SLOT`, baseline `mc_rd_pass`, unit `mc_rd_mask`) | between the DRAM read data and the return buffer | each read beat with its return slot (`RA_W` bits), in RD **issue** order (not arrival order); `slot_cfg` | transform the beat (any fixed-latency pipeline) | back-pressure, drop, reorder or delay irregularly; it must take a beat in any cycle (HBM sends at most one per `BL` = 2 cycles, the interface allows one per cycle) | each cycle of latency adds to every read; published controller-side codecs spend 1-12 cycles (BDI 1, FPC 5, Buddy +11, Compresso 12; profile section 5) |

A study's unit replaces one slot module (`--set RD_SLOT=<module>` or `[harness] unit` for
the read slot), with the slot's port list (`rtl/mc_rd_pass.sv`, `rtl/mc_req_pass.sv`).

## Timing sets and the clock target per set

Data files under `timing/`, every value cited in a comment; loaded by `model/timing.py`
(nanoseconds rounded up to whole clocks). Clocks as loaded (`config.params`):

| Set | Status | tCK | CL | RCD | RP | RAS | RC | CCD S/L | RRD S/L | FAW | RFC | REFI | BL | Source of the core timings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hbm2_u280` | u280 | 1111 ps | 13 | 13 | 13 | 31 | 44 | 2/4 | 4/4 | 14 | 235 | 3510 | 2 | Ramulator 2.1 HBM2_2000Mbps (ns), on the deployed clock, refresh period (HBMxci) and RFC (PG276) |
| `hbm2_u280_gem5` | provisional | 1111 ps | 17 | 11 | 13 | 26 | 38 | 2/3 | 4/6 | 15 | 235 | 3510 | 2 | gem5 HBM_2000_4H_1x64: the other end of the HBM2 band |
| `hbm3_r21` | provisional | 625 ps | 20 | 31 | 26 | 45 | 72 | 2/4 | 4/5 | 24 | 416 | 6240 | 2 | Ramulator 2.1 HBM3_6400Mbps |
| `hbm3_gem5` | provisional | 625 ps | 29 | 23 | 23 | 47 | 69 | 2/4 | 4/5 | 24 | 416 | 6240 | 2 | gem5 HBM_6400_8H_1x64 core timings |
| `ddr5_4800_r21` | provisional | 416 ps | 34 | 34 | 34 | 77 | 111 | 8/12 | 8/12 | 49 | 710 | 9375 | 8 | Ramulator 2.1 DDR5_4800AN, x8 16 Gb |
| `ddr5_4800_micron` | provisional | 416 ps | 39 | 39 | 39 | 77 | 116 | 8/12 | 8/12 | 49 | 710 | 9375 | 8 | Micron 16Gb DDR5 tAA = tRCD = tRP = 16 ns |

`hbm2_u280`'s status means its clock, geometry and refresh are the card's; its core
timings are still simulator values (JESD235D is paywalled; no vendor datasheet was found).

**Clock target per set.** The controller is 1:1 with the command clock, so its target is
the set's tCK: **900 MHz** for both HBM2 sets (the one costed, *Cost*). The HBM3 sets
(1.6 GHz) and DDR5 sets (2.4 GHz) are simulated for behaviour only: no 1:1 controller is
meant to run at those clocks; a real one runs 1:2 (HBM3, 800 MHz, two command slots per
cycle) or 1:4 (DDR5, 600 MHz, four), which this controller does not implement (*The FPGA
and the 1:N question*).

## Counters and coefficients

In the harness (`rtl/mc_counters.sv`, instantiated by `mc_bench_top` and `mc_sim_top`),
never in the controller or a unit: row hits, misses and conflicts (by each request's first
command: RD, ACT, PRE), ACT / PRE / PREA / REF / RD counts, queue occupancy sum and
maximum, refresh-blocked cycles, request and response stalls, response beats, picks
dropped at issue (always 0) and row picks that yielded. The simulation adds the read
latency distribution (request handshake to last beat: mean, p50, p95, max, 32-cycle
histogram). Records carry `port_efficiency` (beats per controller cycle), `gbps`,
`peak_fraction`, `row_hit_rate` / `row_miss_rate` / `row_conflict_rate`, `occ_mean`,
`ref_busy_fraction`, `lat_mean` / `lat_p50` / `lat_p95` / `lat_max` (cycles), `lat_mean_ns`,
`sched_drops`, `row_yields`, the counts, and with `port = "u280"` `port_efficiency_card`
(beats x 3 / cycles, read like the card's port efficiency).

## Validation

### (i) Timing checker clean, no drops, no starvation, under random traffic

`tests/test_mem_ctrl_sim.py::test_random_traffic_timing_clean`: every timing set x both
schedulers (12 runs) under seeded random traffic (sequential runs, a few rows of one bank
revisited, scattered requests; 1-16 beats; random tags, request gaps and response
back-pressure), plus slot units, queue depths 4 to 128, return buffers larger than the
window, the `rbc` map, 4-bit tags with 64-beat bursts, refresh off, and DDR5 at a deep
window. Each passes only if the device model raised no violation (RCD, RP, RAS, RC, RTP,
CCD_S/L, RRD_S/L, FAW, RFC, the refresh interval, the command bus), every response beat
equals the golden stream, the controller's command counters equal the device's, hits +
misses + conflicts equal the transactions fetched, **no pick was dropped at issue**, and
**the oldest request's wait stayed within the starvation bound**. In the last full-suite run all mem-ctrl tests passed (module
testbenches in several configurations, the 12-run timing-set matrix, the configuration runs,
the memory-path units in front, the lint test); the repository suite as a whole: 912
passed, 1 failed (`tests/test_stream_sim.py::test_new_init_sim_in_a_fresh_study`, the
stream harness's, not touched here), 4 skipped.

### (ii) Trends against the card

`example/validate.py` runs the card's own points (the same index lists, the same unit RTL)
through the controller configured as the card's pseudo-channel (`hbm2_u280`, the deployed
`u280` map, all-bank refresh every 3510 clocks, port model `u280`). Configurations were
**stated before the run; none was fitted**: the pipelined controller with the return
buffer the size of the window (as the first, single-cycle version, so the comparison is
the pipelining cost) at FR-FCFS 16/32/64/128 and FCFS 64; a separate return buffer of 256
beats (8 KiB, about the card's 17 x 16 beats in flight) at FR-FCFS 16-128; and the
platform in front, the card's **17-request limit** [M] and **165 ns** platform delay [I,
profile section 6] (`PORT_LIMIT = 17`, `PORT_DELAY = 149`), at FR-FCFS 64 and 128 with the
256-beat buffer. `port_efficiency_card` against the card's `port_efficiency` (tier
`fpga`, sink, mean over repeats); 275 records in `example/results/records.jsonl` (variant
`pipelined`) beside the first version's 125, all bit-exact. Selected columns (the whole
table: `python -m agentsparse.harness.mem_ctrl.example.validate --table`); `single:` is
the first version's single-cycle scheduler, `q` the window, `r256` the separate return
buffer, `port` the platform in front:

| Trend | Point | card | single:frfcfs-q64 | single:frfcfs-q128 | frfcfs-q16 | frfcfs-q64 | frfcfs-q128 | fcfs-q64 | frfcfs-q64-r256 | frfcfs-q128-r256 | frfcfs-q64-r256-port | frfcfs-q128-r256-port |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sequential | pass-through 2 MiB | 0.998 | 0.974 | 1.000 | 0.931 | 0.974 | 1.000 | 0.766 | 1.000 | 1.000 | 0.999 | 0.999 |
| locality | contiguous 4-beat, uncoalesced | 0.925 | 0.974 | 0.999 | 0.936 | 0.974 | 0.999 | 0.767 | 0.999 | 0.999 | 0.918 | 0.918 |
| locality | stride 2 (256 B apart), 4-beat | 0.873 | 0.971 | 0.996 | 0.925 | 0.971 | 0.996 | 0.632 | 0.996 | 0.996 | 0.910 | 0.910 |
| locality | scattered 4-beat | 0.689 | 0.944 | 0.992 | 0.686 | 0.937 | 0.991 | 0.184 | 0.998 | 0.998 | 0.752 | 0.752 |
| locality | scattered 1-beat | 0.207 | 0.685 | 0.767 | 0.435 | 0.650 | 0.752 | 0.100 | 0.662 | 0.764 | 0.222 | 0.222 |
| locality | scattered 8-beat | 0.950 | 0.960 | 0.999 | 0.860 | 0.959 | 0.999 | 0.308 | 0.999 | 0.999 | 0.966 | 0.966 |
| locality | scattered 16-beat | 0.998 | 0.965 | 1.000 | 0.913 | 0.966 | 0.999 | 0.467 | 1.000 | 1.000 | 0.998 | 0.998 |
| one bank | 16 KiB stride, 1-beat | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 | 0.063 |
| one bank | 16 KiB stride, 4-beat | 0.252 | 0.253 | 0.253 | 0.253 | 0.253 | 0.253 | 0.172 | 0.253 | 0.253 | 0.252 | 0.252 |
| one bank | 16 KiB stride, 8-beat | 0.480 | 0.493 | 0.495 | 0.492 | 0.492 | 0.493 | 0.292 | 0.493 | 0.493 | 0.493 | 0.493 |
| one bank | 16 KiB stride, 16-beat | 0.717 | 0.724 | 0.724 | 0.726 | 0.726 | 0.724 | 0.444 | 0.726 | 0.724 | 0.723 | 0.723 |
| two banks | 8 KiB stride, 4-beat | 0.502 | 0.504 | 0.506 | 0.492 | 0.492 | 0.493 | 0.174 | 0.492 | 0.494 | 0.491 | 0.491 |
| two banks | 8 KiB stride, 8-beat | 0.955 | 0.961 | 0.979 | 0.922 | 0.962 | 0.978 | 0.294 | 0.980 | 0.979 | 0.971 | 0.971 |
| regions | 2 regions on one bank, 16-beat | 0.987 | 0.929 | 0.983 | 0.776 | 0.932 | 0.985 | 0.458 | 0.998 | 0.999 | 0.998 | 0.998 |
| regions | 3 regions on one bank, 16-beat | 0.968 | 0.886 | 0.963 | 0.755 | 0.885 | 0.967 | 0.451 | 0.982 | 0.999 | 0.983 | 0.998 |
| regions | 4 regions on one bank, 16-beat | 0.947 | 0.849 | 0.939 | 0.748 | 0.847 | 0.942 | 0.451 | 0.857 | 0.999 | 0.859 | 0.997 |
| regions | 8 regions on one bank, 16-beat | 0.863 | 0.791 | 0.853 | 0.738 | 0.790 | 0.852 | 0.448 | 0.793 | 0.858 | 0.792 | 0.857 |
| regions | 4 regions, 2 requests per turn | 0.998 | 0.969 | 0.998 | 0.926 | 0.968 | 0.999 | 0.613 | 0.998 | 0.999 | 0.999 | 0.998 |
| regions | 4 regions 1 MiB + 4 KiB apart, 16-beat | 0.999 | 0.975 | 1.000 | 0.932 | 0.973 | 1.000 | 0.742 | 0.999 | 1.000 | 0.999 | 0.999 |
| short regions | 2 regions on one bank, 1-beat | 0.127 | 0.277 | 0.526 | 0.163 | 0.484 | 0.718 | 0.077 | 0.309 | 0.799 | 0.180 | 0.165 |
| short regions | 2 regions on one bank, 2-beat | 0.226 | 0.241 | 0.500 | 0.212 | 0.643 | 0.756 | 0.097 | 0.515 | 0.744 | 0.261 | 0.275 |
| short regions | 2 regions on one bank, 4-beat | 0.504 | 0.585 | 0.724 | 0.286 | 0.712 | 0.765 | 0.175 | 0.747 | 0.948 | 0.440 | 0.442 |
| short regions | 2 regions on one bank, 8-beat | 0.905 | 0.814 | 0.948 | 0.522 | 0.831 | 0.946 | 0.299 | 0.981 | 0.999 | 0.801 | 0.859 |
| short regions | 4 regions 1 MiB + 1 KiB apart, 4-beat | 0.595 | 0.639 | 0.874 | 0.499 | 0.616 | 0.859 | 0.213 | 0.879 | 0.973 | 0.643 | 0.636 |
| short regions | 4 regions 1 MiB + 4 KiB apart, 4-beat | 0.918 | 0.974 | 0.999 | 0.932 | 0.974 | 0.998 | 0.736 | 0.999 | 0.999 | 0.922 | 0.918 |
| | **mean abs(model / card - 1)** | | 0.200 | 0.358 | 0.153 | 0.338 | 0.463 | 0.457 | 0.283 | 0.517 | 0.057 | 0.047 |

**What survives pipelining** (the same configuration, pipelined over single-cycle; geometric
mean of `port_efficiency_card` per trend class):

| Class | FR-FCFS q16 | q32 | q64 | q128 | FCFS q64 |
|---|---|---|---|---|---|
| sequential | 1.000 | 0.997 | 1.000 | 1.000 | 0.792 |
| locality | 0.990 | 0.991 | 0.990 | 0.996 | 0.847 |
| one bank | 1.000 | 0.999 | 1.001 | 1.000 | 0.913 |
| two banks | 0.989 | 0.990 | 0.988 | 0.987 | 0.889 |
| regions (bank collision) | 0.997 | 0.990 | 0.999 | 1.002 | 0.816 |
| short regions | 1.076 | 1.455 | 1.332 | 1.135 | 0.906 |

- **The throughput cost of pipelining FR-FCFS is 0-1.3 %** on every class but one; FCFS
  loses 9-21 % (its decision takes two cycles). The two-bank points lose 1.1-1.3 %: a
  pending row pick blocks the next cycle's ACT anywhere (the pessimistic prediction that
  took a 64:1 select off the critical path).
- **The single-bank length sweep survives** at every FR-FCFS configuration (0.063 / 0.253
  / 0.493 / 0.724-0.726 against 0.063 / 0.252 / 0.480 / 0.717): the bank's RC, RAS and the
  burst, from the timing set, nothing fitted. Two banks taking turns still halve it (0.492
  against 0.502 at 4 beats).
- **The bank collision at a 128-entry window survives** (window = return buffer: 0.985 /
  0.967 / 0.942 / 0.852 against the card's 0.987 / 0.968 / 0.947 / 0.863 for K = 2 / 3 /
  4 / 8), and so do **the cures** (two requests per turn 0.999 against 0.998; a 4 KiB
  offset 1.000 against 0.999). **But it does not survive separating the return buffer:**
  with 256 beats of return buffer behind the same 128-entry window the loss is gone for
  K <= 4 (0.999) and only K = 8 keeps it (0.858). The match at q128 was the window being
  shrunk by returned data waiting for the slow port, not the window size itself: a
  coincidence of the first version's coupling, now visible.
- **The short multi-region class is not robust**: on one bank with 2 regions, the
  pipelined and single-cycle schedulers differ by up to 3.9x at the same configuration.
  The outcome depends on cycle-level interleaving there; do not read a trend from it.
- **The 17-request limit and the platform delay explain the short-scattered disagreement.**
  With them in front of a deep window, scattered 1-beat is 0.222 against the card's
  0.207 (every configuration without the platform: 0.43-0.76), scattered 4-beat 0.752
  against 0.689 (without: 0.69-0.998, with q16 matching only by accident), contiguous and
  stride-2 4-beat 0.918 / 0.910 against 0.925 / 0.873, and the short two-region points
  move to the card's side (0.165 / 0.275 / 0.442 / 0.859 against 0.127 / 0.226 / 0.504 /
  0.905). Over all 25 points the mean abs(model / card - 1) is **0.047** (q128) and 0.057
  (q64), against 0.153-0.517 for every configuration without the platform. With the
  platform in front, the collision trend at K = 2-4 disappears at q128 (0.997-0.998) and
  overshoots at q64 (0.998 / 0.983 / 0.859 for K = 2 / 3 / 4); K = 8 matches at q128
  (0.857 against 0.863).

**Two findings.** (1) Pipelining keeps every trend the single-
cycle controller had, at 0-1.3 % throughput (FR-FCFS), and FCFS remains far from the card.
(2) The short-scattered disagreement is the platform: the measured 17-request limit plus
the platform's 165 ns, in front of the controller, bring it within 7-9 % (scattered 1- and
4-beat) and the whole 25-point table to a mean error of 4.7 %. What none of the stated
configurations reproduces at once is the bank collision at K = 2-4 together with the
platform: with the platform in front, a 128-entry window hides the collision and a 64-entry
window overshoots it at K = 4. The vendor controller's window is somewhere between, or its
policy differs; nothing here identifies which, and nothing was tuned to find out.

### (iii) Against Ramulator's published behaviour (by reasoning, not by running it)

Ramulator 2.1 returns read data `nCL + nBL` after the RD and its latency test expects a
row conflict to take `(nRP + nRCD + nCL) tCK` (`tests/latency_throughput/test_fast.py:93-94`),
with no controller pipeline. `sim/test_mc_top.py::idle_latency` measures an idle
controller's closed-bank, hit and conflict reads and requires exactly `model/latency.py`:
Ramulator's DRAM latency plus this controller's 3 + 4 pipeline cycles (+1 under FCFS) plus
the read slot's latency. It holds for every timing set and both schedulers. Ramulator
2.1's FR-FCFS, read buffer of 32 and open-row policy are the `frfcfs-q32` configuration
in spirit; its write buffer, write draining and plugin hooks are not modelled (this
controller is read-only).

## Cost

`python -m agentsparse.harness.mem_ctrl.cost --depth 16 32 64 128 --tier synth_fpga
synth_asic --corner both` and `--depth 64 --tier route_asic --corner both`: `mc_top`
(without the harness's counters) with the read slot's pass-through (`baseline`) and with
`mc_rd_mask` (`candidate`), Vivado 2023.2 out of context at 300 MHz (`synth_fpga`), ASAP7
through ORFS at 900 MHz: pre-layout (`synth_asic`, zero wire parasitics) and post-route
(`route_asic`), at TT (0.70 V, 25 C) and SS (0.63 V, 100 C). The return buffer is a
FakeRAM macro in ASAP7 and block or distributed RAM on the FPGA. Records in
`example/results/records.jsonl`.

**Before (single-cycle scheduler, first version) and after (pipelined), the pass-through
in the slot:**

| Window | FPGA LUT / FF, before | FPGA fmax, before | FPGA LUT / FF, after | FPGA fmax, after (WNS @ 300 MHz) | ASAP7 TT area / fmax, before | ASAP7 TT area / fmax, after | ASAP7 SS area / fmax, after |
|---|---|---|---|---|---|---|---|
| 16 | 3,635 / 1,869 | 127 MHz | 2,761 / 1,829 | 338 MHz (+0.374 ns) | 8,659 um2 / 274 MHz | 6,787 um2 / 1,085 MHz | 5,674 um2 / 897 MHz |
| 32 | 6,427 / 2,341 | 111 MHz | 4,091 / 2,387 | 299 MHz (-0.012 ns) | 11,135 um2 / 246 MHz | 8,478 um2 / 1,192 MHz | 7,054 um2 / 810 MHz |
| 64 | 11,659 / 3,031 | 92 MHz | 6,515 / 3,008 | 275 MHz (-0.305 ns) | 16,296 um2 / 233 MHz | 11,769 um2 / 1,006 MHz | 9,805 um2 / 718 MHz |
| 128 | not run | | 11,813 / 5,348 | 235 MHz (-0.914 ns) | 23,748 um2 / 218 MHz | 15,860 um2 / 896 MHz | 12,525 um2 / 633 MHz |

"Before" includes the harness's counters (inside the first version's `mc_top`; 5 LUT / 423
FF on the FPGA at depth 64); "after" does not. Both ASAP7 columns are the same ORFS flow
(the first version's RTL re-run as it was, for this table; its FPGA numbers
are the first version's records). fmax is slack-implied (pre-layout, zero wire
parasitics). The return buffer is a FakeRAM macro in ASAP7, part of every area here.

**Post-route** (OpenROAD through ORFS, the pass-through in the slot, depth 64, 900 MHz
target; the flow's hold-repair iteration):

| Corner | Area (with the FakeRAM macros, 96 % utilization) | WNS | fmax (slack-implied) | WHS |
|---|---|---|---|---|
| TT | 31,779 um2 | -591 ps | 588 MHz | +12 ps |
| SS | 28,639 um2 | -1,136 ps | 445 MHz | -147 ps |

The pre-layout +117 ps at TT becomes -591 ps after placement and routing: about 700 ps of
wires and buffering on the scheduler's loop (below). The unit variant's route did not finish
(its macro implementation fell back to stubs and retried for over nine hours) and was
stopped; there is no post-route number for the unit.

**The unit's share** (with `mc_rd_mask` over with `mc_rd_pass`, same depth): -2 to +30
LUT and +261 to +265 FF on the FPGA; +156 to +221 um2 in ASAP7 pre-layout at TT (+1.4 to
+2.3 %), +74 to +220 um2 at SS; no post-route number (above).

**Where the clock stands.** `asp asic explain` on the routed paths (TT and SS alike): the
worst path is **stage P's own loop**: a registered pick (`u_core.c_v`, `u_core.r_bank`) ->
the pending-command decode in each `mc_bank` and `mc_chan` (`mc_bank.sv:53`,
`mc_chan.sv:92`) -> the next-cycle legality of every bank -> each entry's candidate bits
(`mc_sched.sv:79-82`, a 16:1 select of its bank's state) -> the oldest-first pick -> the
field select of the winner (`mc_sched.sv:129`) -> the pick registers. Pre-layout at TT it
fits (+117 ps at depth 64); routed it does not, and at SS it does not even pre-layout
beyond depth 16. It is a loop (the picks feed the predictions that make the next picks), so
retiming cannot move it: closing it needs a second pick stage (predictions two cycles
ahead), not attempted (see *Known limits*). Pre-layout at depth 128 the path is the same
loop (TT -5 ps).

### The FPGA and the 1:N question

On the FPGA the 1:1 controller closes 300 MHz at a 16-entry window (338 MHz) and just
misses at 32 (299 MHz); 64 and 128 reach 275 and 235 MHz. But 300 MHz at 1:1 is not what
the card needs: its HBM command clock is 900 MHz, and an FPGA controller at DFI (the
U280's PHY-only mode) would run its logic at the 300 MHz port clock with a **1:3 ratio**:
each controller cycle carries three command-clock phases on the row bus and three on the
column bus. That controller is not built here; the design it needs, in the terms of this
one:

- timers count in phases (load in phases, decrement by 3 per cycle) and answer "earliest
  legal phase" instead of `ok_next`;
- stage P picks up to two RDs per cycle (HBM2 delivers one transaction per BL = 2 phases,
  1.5 per controller cycle at peak), so a second `mc_pick_oldest` over the candidates
  without the first pick and a CCD check between the two, and one row command (RRD_S = 4
  phases allows at most one ACT per cycle);
- stage I places each pick in its earliest legal phase and drives the DFI phase buses;
- the read path takes up to two beats per cycle (two-port return-buffer writes or a
  two-beat-wide buffer), and the read slot's contract becomes two beats per cycle.

The decision logic per cycle grows by about one picker and the phase arithmetic; whether
it then closes 300 MHz is unmeasured.

## Pitfalls encoded

- DRAM read data cannot be back-pressured: the return buffer reserves a slot per request
  at enqueue, and its output FIFO keeps room for every read in flight; a beat with no RD
  outstanding raises `lost`, which fails every simulation.
- A pipelined scheduler must decide on *next* cycle's legality: `mc_timer.ok_next` with
  the pending commands, pessimistic when unsure. `sched_drops` makes a wrong prediction a
  test failure instead of a silent timing violation.
- A prediction that is not monotone breaks the invariant: the FAW ring's "next slot" if a
  pending ACT issues is optimistic if it does not; the conservative answer is the current
  slot's timer with the pending ACT.
- Refresh commands need no prediction: they issue only while the refresh manager has
  stopped the scheduler, and `busy` also stops stage I, so a pick made just before a
  refresh began is dropped, not issued beside a PREA.
- Ripple-carry adders dominate ASAP7 paths (ABC maps them as half-adder chains): the
  harness's 32-bit counters were the first critical path (moved out of the controller) and a
  23-bit address incrementer the second (a request never crosses a page, so 7 bits count).
- A single-cycle starvation case: under FR-FCFS a stream of row hits keeps re-arming RTP,
  so the oldest conflicting request could never precharge. Guard: no RD to the bank the
  oldest entry waits to precharge.
- verible-verilog-format puts every port connection on its own line, so a structural top
  past ~20 instances exceeded the size ceiling while it counted lines (before
  hardware-style 1.4): the controller is front / core / back,
  and the core is scheduler / dram.
- cocotb: a value read before `ReadOnly` in a cycle is stale (a testbench that gated
  allocation on `room` read it a cycle late); writes are refused in the ReadOnly phase.

## Known limits (weak spots)

- **Model controller.** It does not model the U280 controller's look-ahead
  activate/precharge, its age limit, its 12-entry controller queue under the 64-entry
  reorder queue, ECC and scrubbing; the platform in front is two numbers (17 requests,
  165 ns), not a model of the interconnect.
- **Not timing-closed after layout.** The pipelined controller closes 900 MHz pre-layout
  at TT (depths 16-64), not post-route (588 MHz TT, 445 MHz SS at depth 64, SS hold also
  violated), and not at SS pre-layout beyond a 16-entry window (*Cost*). Closing SS would take a second pick stage (candidates
  registered, picked a cycle later, predictions two cycles ahead), which costs a cycle of
  decision latency and the logic to predict two cycles ahead.
- **1:1 command clock.** HBM3 and DDR5 are simulated for behaviour only; no controller
  here runs at their command clocks, and the 1:N controller an FPGA or a production ASIC
  would use is described, not built.
- **Read-only.** The user interface is the memory-path read path; the controller issues
  no writes. WR, CWL, WR recovery and WTR are in the device model and its checker, tested
  there only.
- **Pessimistic predictions** cost 1.1-1.3 % on two-bank traffic (*Validation*).
- **Simplifications in the device model:** read data return as one beat at `CL + BL`; no
  per-bank refresh, power-down, ZQ or ECC; tFAW as a single value; HBM3 as one SID of 16
  banks; gem5's 64-byte HBM3 transaction kept at Ramulator's 32 bytes.
- **Speed:** about 16 k controller cycles per second plus about 25 s to compile.
- Core HBM timings are simulator values even in `hbm2_u280`.

## What a PHY-level card deployment would take (for the record only; not attempted)

The U280's HBM IP has a "PHY Only Mode" (PG276) that removes the hard controller and exposes
the PHY at DFI, as DRAM Bender does on a U50. Deploying this controller there would need:
a DFI adapter (phases per controller clock, read-data valid alignment, DFI timing
parameters) and its training/initialisation sequence (mode registers, which PHY-only mode
leaves to the user); the 1:3 controller sketched above; real JEDEC HBM2 timings for the
stack (still unknown); write support, ECC if wanted; a new link configuration without the
HMSS controller path; and the same bit-exact host checks as the memory-path harness. Until
then the card can measure a unit only at the port (memory-path).
