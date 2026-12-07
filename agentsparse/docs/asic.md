# ASIC cost numbers: ASAP7 synthesis and OpenROAD post-route (`asp asic`)

`agentsparse.asic` measures and estimates standard-cell area, timing, and switching-activity
power on the ASAP7 predictive 7 nm PDK across two tiers (`docs/contracts/results.md`):

| Tier | What runs | Records & `estimated` status |
|---|---|---|
| `synth_asic` | ORFS Yosys + ABC synthesis against the requested corner's LEF-corrected liberties, plus OpenSTA with ideal clocks and **zero wire parasitics** | `area_um2` (`area_logic_um2`, `area_macro_um2`), `cells`, `wns_ps`, `fmax_mhz` — **always `estimated: true`** |
| `route_asic` | Full OpenROAD-flow-scripts: synthesis, floorplan, macro packing, placement, CTS (with hold repair), global/detailed route, OpenRCX parasitic extraction, and OpenSTA sign-off | Area/timing record (`estimated: false` unless black-boxed or fallback): `area_um2`, `wns_ps`, `whs_ps`, `fmax_mhz`, `drc_violations`, `antenna_nets`; separate power record(s): `power_dyn_w`, `power_leak_w`, macro split |

*(Developer internals — FakeRAM2.0 packing geometry, PDN experiments, OpenSTA Tcl pin-activity
hooks, retry loops, and encoded ORFS pitfalls — live in
[`agentsparse/asic/DEVELOPING.md`](../agentsparse/asic/DEVELOPING.md).)*

## 1. Commands

From a study root (`--flavor rtl`, reading `hw/rtl/*.sv` and `hw/rtl/gen`):

```bash
asp asic                                      # pre-layout synth_asic, TT corner
asp asic --corner both                        # pre-layout, TT and SS
asp asic --route --corner both                # post-route route_asic at [target] clk_mhz
asp asic --route --fmax                       # iterative routed fmax search (--fmax-iters 3)
asp asic --route --set K=32 --set N_IN=1024   # overridden point (renders build/<point>/gen/)
asp asic --route --role baseline --set K=704  # builds [baseline] params, records against K=704
asp asic --route --top SUBMODULE              # cost one submodule (e.g. datapath without RAMs)
asp asic --route --blackbox g_topk.u_select   # stub named instance(s), subtract stub area (~)
asp asic --route --activity gate              # post-route gate-level VCD/SAIF activity power
asp asic explain [--group reg2reg]            # map worst STA path back to RTL operators & lines
asp asic pairs [--metric power_dyn_w]         # check corner/clock/activity/vector pairing
```

Outside a study, pass `--sources ... --top T --include DIR [--records FILE] [--workdir DIR]`
(`--set` is refused with `--sources` so derived parameters in `model/config.py` are never
silently skipped). Re-runs in an unchanged workdir (`inputs.sha256` match) reuse completed
ORFS stages.

## 2. Corners & the TT liberty area correction

- **Corners:** `tt` (RVT 0.70 V, 25 °C), `ss` (0.63 V, 100 °C), `ff` (0.70 V, 25 °C), or
  `both` (`tt` + `ss`). Both `synth_asic` and `route_asic` stamp `params.corner` and
  `params.clk_mhz`, so `asp results fidelity` and `vs_baseline` pair strictly within one
  corner and clock.
- **TT liberty fix (`platform.corrected_libs`):** Upstream ASAP7's
  `asap7sc7p5t_INVBUF_RVT_TT_nldm_201020.lib` lists `INV`/`BUF` areas at 16× their LEF
  footprint and `CKINVDC` clock inverters at area `0`, causing ABC to map logic inverters to
  oversized `CKINVDC` cells (~1.7× area inflation at TT). `agentsparse.asic` automatically
  substitutes LEF-consistent cell areas in a scratch copy under `build/` (leaving `orfs_root`
  untouched). TT records made before this correction carry the inflated area **and the
  `CKINVDC` timing** (their slack and fmax are wrong too). **Do not compare pre-2026-11-21
  TT records against post-fix TT or SS records without re-running TT.**

- **One library setup for both ASAP7 paths (`platform.corner_libraries`):** ORFS
  synthesis (`asp asic`), the sign-off OpenSTA run and the standalone pre-layout step
  (`hwtools.synth.asap7_sta`, the replay harness's `synth_asic` and the library's data
  sheets) read the same corner's liberties (the corrected copies above) and the same
  dont-use list, and map flops from the same flop liberty.
- **Asynchronous-reset flops (the vendored PULP cells):** the release's only flop with an
  asynchronous clear or preset, `ASYNC_DFFHx1_ASAP7_75t_R`, matches the platform's
  dont-use pattern `*x1_ASAP7*`, so with the platform's lists yosys stops at flop mapping
  (`dffs with async set or reset are not supported`). ORFS's own async-reset designs
  (`designs/asap7/{ibex,jpeg,sha3,ethmac}`) set `DFF_LIB_FILE` to the corner's SEQ
  liberty as shipped, which lifts the dont-use list for every flop. Both paths here use
  that knob with a narrower file: the SEQ liberty with the platform's dont-use cells
  marked except the flops whose liberty `ff` group has a `clear` or `preset` (found in the
  file, not by name). A design without async-reset flops maps exactly as before (checked:
  identical netlist); one with them gets `ASYNC_DFFHx1` (0.379 um2, larger than the
  `DFFLQNx2` + clock inverter a plain flop becomes). The cells are not converted or patched.
- **Reset recovery and removal are reported, not folded in:** records of a design with
  async-reset flops carry `async_flops`, `recovery_ps` and `removal_ps` (OpenSTA's
  `**async_default**` group) and say so in the note; `wns_ps`/`whs_ps` are over all checks,
  so a recovery or removal violation fails them too. The reset port is timed like any
  input: at the io delay in `asp asic` (20 % of the period), at 0 in the pre-layout step,
  where a reset driven straight from a port can show a small negative removal slack
  (measured: -6.4 ps on several PULP fixtures); in a design the reset comes from a flop.
- **slang before the ASIC yosys:** the ASIC yosys has no `read_slang` and its own parser
  rejects the PULP cells, so a design holding a vendored cell is elaborated through slang
  by the site yosys to one flat plain-Verilog file first (`asic.design.elaborate_vendored`,
  `hwtools.synth.slang_elaborate`, which also lowers the `$bwmux`/`$bmux`/`$demux` cells
  the ASIC yosys cannot read); `asp_ram_sdp` and `asp_fifo` stay instances so the memory
  modes still apply. The RTL simulation for activity uses the original sources.
- **What still differs between the two pre-layout paths:** ORFS runs its own synthesis
  script (full-adder extraction and the platform's adder map, ABC speed script,
  `hilomap`, `insbuf`, `-flatten`), times with a 20 % io delay and reads the sign-off
  script; the pre-layout step runs `synth -flatten`, plain `abc -D`, io delay 0, and its
  own short STA script. Measured on three PULP cells (`counter`, `spill_register`,
  `stream_fifo`) at TT, 300 MHz: 126.1 um2 / 815 cells (ORFS) against 129.3 um2 / 909
  cells (pre-layout step), 135.6 um2 / 977 cells routed.

## 3. What difference is resolvable (~1 % rule)

Across utilization sweeps (30–50 %) and net-renaming runs that preserve identical logic on
600–8,500-cell designs, OpenROAD post-route logic area moves by **0.4–1.1 %** due to ABC
tie-breaking and placement/buffering non-monotonicity (`pre-layout` vs `post-route` can flip
the sign of a 1 % delta).

- **Pre-layout is not a bound on routed.** The `synth_asic` netlist is the one before ORFS's
  floorplan step removes synthesis buffers and resizes cells, so its area and slack are
  neither a lower nor an upper bound of the routed ones (the one measured pair, on a
  sparsify unit, was 106.8 um2 pre-layout against 83.0 um2 routed, at TT before the
  liberty correction above).

- **Rule for studies:** Treat routed area differences **under ~1–2 %** as floorplan noise,
  compare candidate and baseline at the **same `--utilization`** (default `40 %`), and use
  datapath scope (`--top`) when large SRAM macros would otherwise mask logic differences.

## 4. Clock, `--fmax`, and `asp asic explain`

Input/output delays default to 20 % of the clock period. Without `--fmax`, `fmax_mhz` is the
slack-implied bound `1e6 / (period_ps - wns_ps)` at the target clock. With `--fmax`, ORFS
re-implements iteratively at tightened periods (`--fmax-iters`, default 3) until routed setup
and hold both close within 3 % of the period (preserving the target-clock figure in
`fmax_implied_mhz`). Any negative routed `wns_ps` or `whs_ps` marks the record `ok: false`.

**Worst path by endpoint group**. `wns_ps` and `fmax_mhz` are the worst path's,
and the worst path can be a handshake from an input to an output port (`out_ready ->
in_ready`), the same in a unit and its baseline. `synth_asic` records therefore also carry:

| Metric | Meaning |
|---|---|
| `slack_reg2reg_ps`, `slack_in2reg_ps`, `slack_reg2out_ps`, `slack_in2out_ps` | each endpoint group's worst slack at the target clock |
| `datapath_slack_ps` | the worst of in2reg and reg2reg: the datapath's slack at the target clock, the quantity to compare |
| `fmax_datapath_mhz` | implied from `datapath_slack_ps` at the target clock, as `fmax_mhz` is |
| `worst_is_datapath` | false when the worst path runs to an output port; the run then warns, and the dossier marks a timing answer "timing of a port path" |

An in2reg path starts after the input delay, which is a share of the period, so
`fmax_datapath_mhz` moves with the target clock (one exact multiplier: 806.8 MHz at 300 MHz,
1,416.2 MHz at 1500 MHz). It is no clock-independent fmax: compare it, and
`datapath_slack_ps`, only between runs at one clock (`vs-baseline` pairs only those). To
time the datapath as the worst path, synthesize at a clock where it is critical.

`asp asic explain` intersects the RTL fan-out of the critical startpoint register (`*_q_reg`,
preserved via `tcl/synth_named.tcl`) with the fan-in of the endpoint register on an
unoptimised Yosys flattening, printing every source operator (`file:line`) and flagging
ripple-carry `HA`/`FA` chains.

## 5. Memories (`--memory macro` vs `flops`)

- **`asp_fifo`:** Always synthesized as flip-flops (combinational FWFT read).
- **`asp_ram_sdp` (`--memory macro`, default):** Generates a FakeRAM2.0 dual-port SRAM macro
  (LEF/Liberty/Verilog, bit-sliced above 128 bits, refused above `AW = 16` or 4 Mbit) placed
  along the core edges, reporting `area_macro_um2`, `power_macro_dyn_w`, and
  `power_macro_leak_w` separately from logic. If ORFS macro routing fails, the flow falls back
  automatically to register stubs + abstract LEF macro area (`estimated: true`, note
  `"FALLBACK..."`).
- **`--memory flops`:** Synthesizes RAMs as flop arrays (recording standalone pre-layout share
  in `area_flop_mem_um2`).
- **A study's own memory module** (hardware-style S9 (d), the inference template with
  byte enables or a read enable): not swapped for a macro. Only `asp_ram_sdp` instances
  are; any other array becomes flops, so the study's ASAP7 area and power count it as flop
  storage. A gap, not yet closed: a study that needs the macro uses `asp_ram_sdp`.

## 6. Switching activity & power (`default-activity`, `rtl`, `gate`)

Power is written as a standalone `cost` record with `workload` naming the activity source:

1. **`default-activity` (`estimated: true`):** Vectorless 0.1 toggle/cycle input propagation.
   **Never quote `default-activity` for a design comparison** — on multiplier datapaths it
   mis-ranked approximate vs exact power by >2× (`0.41×` vectorless vs `0.86×` simulated).
2. **`--activity rtl` (`workload = "rtl:<set>"`):** Maps cocotb VCD toggles onto ports, named
   `*_q_reg` flip-flops, and FakeRAM read pins (`estimated: false` when `activity_coverage >=
   0.90`, else `estimated: true`).
3. **`--activity gate` (`workload = "gate:<set>"`, the number to quote):** Replays the VCD
   port stimulus on the routed gate-level netlist (`6_final.v`, clock tree and hold buffers
   included) in Verilator, checking cycle-by-cycle output parity (`gate_bit_exact`, `<= 0.1 %`
   reset-edge tolerance) and annotating 100 % of driven nets.

The activity window is the testbench's whole simulation, resets and idle gaps included: a
power number is only as representative as the testbench's traffic.

## 7. Known limits

Predictive PDK (for relative architectural comparisons, not foundry sign-off); zero-delay
gate simulation omits glitch power; FakeRAM2.0 liberties are characterized only at 0.70 V
(nominal macro timing/power used at SS), lack macro PDN straps (`PDN-0018`), and gate-level
activity replay is not yet exercised with FakeRAM macros; ASAP7's ORFS rules map positive-edge
flops to `DFFLQN` + inverter (async-reset flops to `ASYNC_DFFHx1`, section 2); gate-level
activity (`--activity gate`) of a design holding vendored cells is not exercised yet; no IR-drop, multi-corner single-DEF sign-off, or GDS export.
