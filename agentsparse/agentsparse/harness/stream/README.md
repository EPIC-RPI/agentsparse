# Stream harness

A stand-in landing spot for a framed `valid`/`ready` dataflow stage (`docs/contracts/harness.md`,
*Stream harness*): a codec, quantizer, scaler, filter, or link stage between a producer and a
consumer. The harness supplies configurable gapped/stalled traffic in simulation, a
registered pass-through **baseline** (`st_passthrough`), wrapper counters, protocol monitors,
and a 300 MHz U280 card kernel (`st_krnl`, linked and verified bit-exact across 60 `fpga`
records; see [`CALIBRATION.md`](CALIBRATION.md)).

## Quick start

```bash
asp new my_codec --flavor rtl --harness stream
asp -C my_codec harness init                     # starter unit, golden model, tb, points
asp -C my_codec harness sim                      # unit + baseline across harness_points.json
asp -C my_codec results vs-baseline --metric in_beats_per_cycle
asp -C my_codec deploy build [--set IN_W=256 --set OUT_W=512] [--build-dir B]
asp -C my_codec deploy status --build-dir B
asp -C my_codec deploy run --lock <lockfile> --points card_points.json --build-dir B
asp -C my_codec deploy cost --build-dir B
```

`asp harness init` writes `hw/rtl/<unit>.sv` (a copy of `st_passthrough`),
`hw/rtl/gen/st_params.svh`, `model/<unit>.py` (`run` and `job`), `model/test_<unit>.py`,
`tb/<unit>/test_<unit>.py`, `harness_points.json`, and a walkthrough section. Built-in units:
`st_passthrough` and run-length encoder `st_rle`.

## Interface & parameters

```text
clk, rst_n
cfg_user  [CFG_W]       unit-specific static configuration, stable across the frame
in_valid,  in_ready,  in_data  [IN_W],  in_last     framed input stream
out_valid, out_ready, out_data [OUT_W], out_last    framed output stream
```

Widths come from `st_params.svh` (`ST_IN_W`, `ST_OUT_W`, `ST_CFG_W`): `IN_W` and `OUT_W` are
multiples of 8 in `8..1024` (defaults `32` and `64`), with one dividing the other (`asp_width`
adapts the baseline). Every job is one frame (`out_last` handshake ends the job, so **every
frame must emit at least one output word**). Study `model/config.py` overrides `IN_W`,
`OUT_W`, and `CFG_W` ahead of harness defaults; `asp regress --regen` rewrites
`st_params.svh` with `params.svh`, and a `--set` point renders both. Golden tests and benches
read them with `model.config.env_params(...)`: under the flow the point's values
(`ASP_PARAMS`), outside it (`python -m pytest model`) the study's `config.PARAMS` (the
starter's model test passes them; with no argument, the study at or above the working
directory). Before 2026-11-27 outside the flow they read the harness defaults, so a study at
`IN_W = 256` had every word refused (`tests/test_harness_headers.py`).

## Traffic modes & bridge captures

```json
{"unit": "st_rle", "point": {"n": 4096, "mean_run": 4}, "source": "random",
 "source_prob": 0.7, "consumer": "throttled", "throttle": 2863311530, "seed": 3,
 "with_baseline": true}
```

- **Source (`source`):** `full` (every cycle), `pattern` (32-bit `source_pattern`), or
  `random` (seeded `source_prob`). Point knobs may also feed a captured model tensor via
  `{"capture": "captures/<stem>", "role": "input", "spec": "spec.json", "limit": N}`.
- **Consumer (`consumer`):** `sink` (always ready — **measure throughput in `sink` mode**),
  `throttled` (32-bit `throttle`), or `check` (random `ready_prob` back-pressure).

## Counters & coefficients

Wrapper counters (`rtl/st_wrap.sv`, `rtl/st_counters.sv`): `busy_cycles`, `in_beats`,
`out_beats`, `in_stall_cycles` (`in_valid && !in_ready`), `out_stall_cycles`
(`out_valid && !out_ready`), `latency_cycles` (first `in` handshake to first `out`
handshake), and output checksum. Derived metrics: `in_beats_per_cycle`, `out_beats_per_cycle`,
`latency_cycles`, `cycles`, stall counts, and `protocol_violations`. A unit that gives a
different number of output words per input beat than the baseline (`IN_W / OUT_W`: a codec,
a reducer, a histogram) is not compared like for like by the beats-per-cycle ratios, whose
baseline value is then set by its own output volume: compare cycles per input beat
(harness contract, stream, "Baseline"; `asp harness sim` and the dossier say so).

## Protocol monitors (`agentsparse.harness.lib.monitor`)

Attached automatically in stream testbenches and usable in any study testbench:

```python
from agentsparse.harness.lib.monitor import attach
mon = attach(dut, streams=["in", "out"])                          # V1..V3 valid/ready/last stability
mon = attach(dut, scope=dut.u_unit, streams=["out"], reqrsp=True) # + R1..R5 memory-path tag/burst rules
mon = attach(dut, fifos=[(dut.u_unit.u_fifo, 16, True)])          # + F1..F5 FIFO overflow/count/credit
```

Raises `ProtocolError` on the offending cycle by default (see `agentsparse/harness/lib/walkthrough.md`).

## Card architecture, pitfalls & limits

On the card (`st_krnl`), `st_mp_feed` reads frames from HBM through `mp_passthrough`, gates
them by `source_pattern`, re-cuts widths into `IN_W` frames and `OUT_W` beats, and exposes
unit-side counters + `latency_cycles` + checksum through AXI-Lite window `0xC00+` (`st_axil_rd`).
Bitstream links take **~1.5–2 h** (96 min measured at 300 MHz); always serialize card runs
with `asp deploy run --lock <lockfile>` (`docs/getting-started.md`).

- **Pack-then-serialise bubble (`asp_width`):** Because `asp_width`'s packer stalls input
  while its packed word waits, feeding a 2-cycle serialiser directly caps throughput at
  `K/(K+1)`; place a 2-word `asp_fifo` after the packer (as `st_passthrough` does).
- **Seed separation:** `seed` in a point configures the unit's data; `mem_seed` seeds the
  memory model.
- **Limits:** Non-overlapping frames, one frame per job: a pipelined unit's steady state
  across frames is not measured; baseline is always `st_passthrough` on the same input;
  on the card `IN_W`/`OUT_W` must divide or be multiples of `BEAT_W` (`256`); combinational
  `valid`-from-`ready` paths (`S6`) are checked statically by `asp lint`, not at runtime.
