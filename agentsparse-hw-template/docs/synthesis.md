# Reading the synthesis feedback

`asp regress` (step `synth_fpga`) and `asp synth` write one **record** per number into
`results/records.jsonl` (contract `results.md`; query with `asp results table`) and keep
the tool reports under `build/<point>/`. This is how to read them, and how not to
over-read them. Numbers below are from the worked examples on the reference host
(Vivado and Vitis HLS 2023.2, xcu280-fsvh2892-2L-e, 300 MHz), measured 2026-11-20.

## What the rtl step runs

| Backend | Tool | Time | Record |
|---|---|---|---|
| yosys | `synth_xilinx -family xcup` | seconds | `cost` / `est_fpga`, `estimated: true`, LUT/FF/DSP/carry, no timing |
| Vivado synth | `synth_design -mode out_of_context` at `[target] clk_mhz` | ~90 s with startup | `cost` / `synth_fpga`: `lut`, `ff`, `dsp`, `bram_tiles`, `uram`, `lut_as_memory`, `carry8`, `wns_ns`, `logic_levels` |
| Vivado route (`asp synth --impl`, `--through route_fpga`) | + opt / place / phys_opt / route | ~2.5 min total for the worked example | `cost` / `route_fpga`: as above; power (`power_dyn_w`) in a `cost` record of its own, with its activity source in `workload` |
| clock search (`asp synth --fmax`) | binary search of `vivado.ooc` runs | one run per probe | `fmax_mhz` with the bracket, `bracketed` and `converged` in the note |

Each backend is reported SKIPPED when its tool is absent. A negative WNS fails the
regression. Reports: `build/<point>/synth/vivado/` (`synth_*.rpt`, `impl_*.rpt`,
`vivado.log`) and `build/<point>/synth/vivado_result.json`. Worked example: yosys 49 LUT /
50 FF; Vivado synth 32 LUT / 50 FF, WNS +2.627 ns; route 30 LUT / 50 FF, WNS +2.445 ns.

## The fields

- **`wns_ns`**: worst negative slack at the target clock. Positive means the unit meets
  `clk_mhz` with that much margin per cycle; negative fails the regression.
- **utilization**: normalize against the device before calling anything big:

  | U280 resource | Total |
  |---|---|
  | CLB LUTs | 1,303,680 |
  | CLB registers | 2,607,360 |
  | Block RAM tiles (36 Kb) | 2,016 |
  | URAM | 960 |
  | DSP48E2 | 9,024 |

  A unit using 30 LUTs is 0.002 % of the device; ten thousand LUTs is under 1 %. What
  usually binds first on this part is HBM ports and BRAM, not LUTs.
- **critical path** (`vivado_result.json`): source and destination registers, logic
  levels, and the split between logic and route delay. Logic-dominated paths want
  pipelining or a shallower operator; route-dominated paths want fanout reduction.
- **yosys** is an estimate and is recorded as one. Its LUT error against Vivado is
  design-dependent and has no fixed sign: 25-45 % high on an earlier attention core,
  46 % low on the multiplier-heavy top-k matvec (3969 vs 7409), 53 % high on this worked
  example (49 vs 32). FF counts agree within 1-2 %. Compare variants of one design with
  it, never quote it as a Vivado number.

## What out-of-context numbers do not tell you

- **No I/O timing.** Ports are unconstrained; a real design adds the paths from and to
  whatever the unit connects to.
- **No congestion, and no bound on the linked clock.** The unit is placed alone on an
  empty device. Inside a full bitstream (Vitis shell, HBM controllers, other kernels) the
  loss is not a fixed fraction: links on this card have cost from under half a nanosecond
  (small kernels) to several nanoseconds or no route at all (a unit of about 100k LUT
  that met 300 MHz out of context). Before a link, `asp fit` places and routes the kernel
  in the region the platform leaves it; the package's `docs/fit.md` and `docs/commands.md`
  ("Out-of-context timing is not a bound") say how far each estimate goes.
- **A loose target hides fmax.** Vivado stops optimizing once constraints are met. WNS of
  +2.6 ns at 300 MHz does *not* mean the unit runs at 1/(3.33-2.6) ≈ 1.4 GHz. Use
  `asp synth --fmax`.
- **Synthesis WNS is not routed WNS.** For a serious claim use `asp synth --impl`; on the
  worked example synthesis said +2.627 ns and routing +2.445 ns, larger units move more.
- **Static power is the device's, not the unit's.** The power record keeps dynamic power
  only.

## Warnings you can ignore

Out-of-context mode always emits `HD.CLK_SRC` and `HD.PARTPIN_LOCS` warnings (no I/O
placement — expected). On tiny units with large slack the placer says "Timing had been
disabled during Placer" and "no critical terminals were found"; the timing report is still
valid. Everything else — unconnected ports, removed sequential elements, unreachable case
items — is about *your* RTL and worth reading.

## hls flavor: csynth and cosim

`asp regress` runs Vitis in `build/<point>/hls/`: csim and csynth in one run, then the
co-simulation (the `cosim` step, right after `sim_rtl` and before any Vivado step) on the
same project, with `--through cosim`, or on the way to a later step when `study.toml` has
a `[cosim]` section; it records each and writes `build/<point>/hls_result.json`. A
co-simulation that stops making progress is ended by a watchdog and recorded as failed
(the package's `docs/verification.md`).

**Known gap: the worked example does not pass Vitis' co-simulation.** Its free-running
(`ap_ctrl_none`) top with registered axis ports still holds its last output word when the
simulation ends (273 of the 274 words the C side wrote), so Vitis' C post-check fails;
that is why this template's `study.toml` leaves `[cosim]` commented out. Without Vitis HLS
the C model still runs under g++ (`asp regress --through sim_c`), the `hls` step is
skipped, and `--through sim_rtl` fails for lack of generated RTL (checked 2026-12-02).

csynth's estimate is its own tier, `est_hls` (`results.md`); the Vivado numbers of the
same point, on the exported RTL in its wrapper, are `synth_fpga` and `route_fpga`.

The figures in the list below were measured on an earlier, memory-mapped (`m_axi`)
version of the hls worked example (n = 256), not on the current stream version; they show
how to read each field and what an `m_axi` unit costs.

- **estimated clock** against the target: csynth's estimate of the longest combinational
  path (2.433 ns against 3.333 ns). The `est_hls` record carries `est_wns_ns` = target -
  estimate and `est_fmax_mhz` = 1 / estimate, both `estimated: true`; an estimate above
  the target fails the regression.
- **loop II** (record note and console line): one entry per loop label. II=1 on the
  element loop means one element per cycle; II=2 halves throughput and is what a shared
  `m_axi` bundle costs.
- **`latency_max_cycles`** (csynth, worst case at the trip count in `directives.tcl`: 404)
  against **cosim** `cycles` (the measured worst call: 482 cycles at n = 256, 218 for the
  4-element cases). The difference is AXI start-up. The cosim record's `cycles_per_elem`
  divides the worst call by the largest case's n (1.88 here), start-up included.
- **missed bursts**: Vitis's message HLS 200-1603 is echoed in the step line. On the
  worked example, putting the scalar `count` on the bundle of a streamed array cost that
  array its burst: cosim 1310 cycles with count on x's bundle, 1466 on out's, 482 on its
  own bundle.
- **resources**: csynth's estimate at `est_hls` (LUT, FF, DSP, BRAM_18K halved into
  36 Kb tiles, URAM), `estimated: true`. The AXI adapters dominate a small unit (5485 LUT for a
  datapath of a few dozen), so compare variants, not absolutes.
- **`portable_rtl`** (record note): true when Vitis instantiated no Xilinx IP; floating
  point and some dividers set it false, and that RTL cannot feed the ASIC flow.

## FPGA to ASIC: the optional ASAP7 step (rtl flavor)

`asp asic` (the package's `asic` subpackage) maps the RTL onto the ASAP7 7 nm predictive
library with yosys and ABC and times it with OpenSTA, or runs OpenROAD to post-route. The
earlier one-module version of the worked example measured 383 cells, 47.8 µm², worst
slack +2769 ps at 300 MHz before layout.

- **`area_um2`, `cells`** — standard-cell area after mapping; no wires, no memories, no
  fill. **`wns_ps`, `tns_ps`** and the critical path — OpenSTA with zero wire
  parasitics and zero I/O delay, so optimistic like the FPGA's out-of-context numbers,
  and in picoseconds (ASAP7's liberty unit). `timing_met` at `clk_mhz` is part of
  the verdict when the step runs. Everything carries `estimated: true`: pre-layout, for
  comparing variants, never a tape-out claim.

What changes between the FPGA and ASIC readings of the same RTL:

- **Reset style.** The ASAP7 library exposes no asynchronous-reset flop to yosys's
  `dfflibmap`; RTL with `always_ff @(posedge clk or negedge rst_n)` fails mapping with
  `dffs with async set or reset are not supported`, while Verilator, yosys `synth_xilinx`
  and Vivado accept it unchanged (measured: identical 30 LUT / 50 FF, WNS +2.63 ns either
  way). That is why unit code uses a synchronous `rst_n` only (`hardware-style.md` S5).
  Vitis HLS kernels with AXI
  ports are synchronous active-low regardless (`-reset_async` is ignored with
  "Reset is fixed to synchronous and active low"), so HLS-emitted RTL is ASIC-mappable
  on this point by construction.
- **BRAM inference vs SRAM macros.** Vivado infers block RAM / URAM from arrays; yosys
  with a standard-cell library turns every array into flops, so a unit with real memories
  gets an absurd ASIC area and a misleading critical path. Keep memories behind a
  module boundary (a memory compiler macro or a blackbox replaces it) and read the ASIC
  number for the logic only.
- **The `` `define`` header.** Parameters are a `` `define`` header, not a package,
  because yosys's frontend cannot parse `import pkg::*`; the same header serves both
  flows via `-I`. HLS-emitted RTL with per-instance `$readmemb` needs `read_verilog -defer`
  (the framework wrapper does this).
- **IP-free RTL.** Nothing that instantiates a Xilinx primitive or IP (DSP48, BRAM
  macros, floating-point cores) synthesizes for ASIC; write inference-friendly RTL and, for
  HLS units, keep `portable_rtl` true (`build/hls_result.json`).
- **A loose target is still loose.** +2.77 ns of slack at 300 MHz on ASAP7 is a lower
  bound on fmax exactly as the FPGA case is; search the clock to learn it.

## Seam check (archived)

**Archived: do not use in a new study.** The package's `docs/archived.md` explains why
(the landing-spot harnesses replaced it). The check still runs for an older study that has
the section, as described here.

Only a study with a `[seam]` section in `study.toml` runs it, as the last step: the
synthesis result is compared with one slot of an architecture manifest
(`agentsparse.arch`, one schema; the template's former single-slot `model/arch.json` form
still loads). It checks the interface (rtl: the slot's clock and reset port names; hls:
`m_axi` bundles against HBM channels, `s_axilite` control) and the budget, and names the
basis: Vivado post-route, Vivado post-synthesis out-of-context, or the csynth estimate.
All are estimates of the post-route figure a budget is measured with; near the budget,
re-check with `asp synth --impl`. Without synthesis numbers the budget is skipped, not
failed, and a yosys estimate is never enforced. Report: `build/<point>/seam_check.json`.
