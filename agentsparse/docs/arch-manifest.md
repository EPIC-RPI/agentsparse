# Architecture manifest (`arch.json`)

> **Archived.** The `[seam]` check and `kernel-slot` convention belong to pre-1.0 studies of
> the archived attention accelerator (`docs/archived.md`). New studies use the five
> standalone harnesses (`docs/harnesses.md`) without a `[seam]` section.

The seam a pluggable core must fit, for the **optional** seam check: only a study whose
`study.toml` has a `[seam]` section (`manifest`, `slot`) runs it, as the last step of
`asp regress`. A standalone study (most of them) has none. Reference implementation:
`agentsparse.arch` (`load`, `normalize`, `validate`, `check`, `check_interface`).

## Fields (the one schema)

- `name`, `description`, `reference`
- `platform.part` — FPGA part; `platform.clk_mhz` — the clock every slot must close at
  unless the slot sets its own `clk_mhz`; `platform.hbm_channel_gbps`;
  `platform.device.{lut, ff, bram_tiles, uram, dsp}` — totals for normalization.
- `slots.<name>`:
  - `count` — instances (compute units) of this slot.
  - `clk_mhz` — optional per-slot clock.
  - `interface` — control and memory protocols, beat width; `rtl.{clock, reset}` — port
    names an rtl unit must expose; `hbm_channels` — the channels an HLS wrapper may bundle
    onto.
  - `channels` — HBM pseudo-channel assignment per memory argument, per instance.
  - `budget.{lut, lut_as_memory, ff, bram_tiles, uram, dsp}` — per-instance ceiling.
  - `throughput` — what the stage must sustain.

`load()` also accepts the single-slot form the hardware template wrote before 2026-11
(`anchor`, `part`, `slot` with `name` and `clock_mhz`) and converts it to this schema
(`converted_from` is set), so an old study's manifest still loads.

## Verdicts

`check(result, arch, slot)` accepts any synthesis result (`vivado.ooc`, `yosys_xilinx`, an
HLS csynth result) and returns `{ok, basis, estimated, resources{k: {used, budget, ok,
fraction}}, clock{target_mhz, achieved_mhz, ok}, device_fraction_all_instances, note}`.
`basis` is `post-route (OOC)`, `post-synthesis (OOC)`, `yosys estimate` or `csynth
estimate`, and `note` describes that basis. `estimated` is true for yosys and csynth
numbers: they can fail a budget early but cannot pass it; only post-route or silicon
numbers settle it (the attention core's csynth LUT estimate was 2x its post-route count).

`check_interface(arch, slot, flavor, sources)` checks the rtl port names or the HLS
interface pragmas against the slot (`ok` is None when the slot declares nothing to check).

## Example

`docs/examples/arch_u280_attention.json` describes the attention accelerator: four
compute units on disjoint HBM channels under the Vitis shell, budgeted from the measured
post-route footprint of one CU (the kernel-slot harness of `harness.md`).
