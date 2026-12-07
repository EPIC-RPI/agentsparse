# `asp project`: projection models and landing spots

> **Optional — after your first study.** A projection re-prices measured harness coefficients
> under stated equations for a subsystem you cannot build here. Every landing spot except the
> U280 reference (`u280_hbm_port`) is **provisional**: its purpose is to show **what would
> have to be measured** to narrow an uncertainty band, never to forecast silicon performance.
> Skip `asp project` in a first study unless your brief explicitly asks a transfer question.

## 1. Commands & registered models

```bash
asp project list                                  # registered projection models
asp project memory_bound_stream --describe        # inputs, assumptions, outputs
asp project request_pricing --tier model --set fixed_from=preamble_cycles \
    --spot nvidia_tma_h100                        # re-price each design point at a spot
asp project request_pricing ... --spot 'nvidia_tma_h100[ops_in_flight=6]'  # pin one range
asp project end_to_end_share --tier projection --set share=0.26            # Amdahl band
asp project spots                                 # list all landing spots
asp project spots --spot nvidia_tma_h100          # inspect coefficients & checklist
asp project compare --metric cycles --measured fpga --model request_pricing
```

| Model | Reads from records (candidate & baseline) | Stated settings (`--set`) | Emits |
|---|---|---|---|
| `memory_bound_stream` | `bytes_read`, `port_efficiency` | `channel_gbps`, `channels` (`1`), `jobs` (`1`) | `time_us`, `gbps`, `speedup` |
| `request_pricing` | `requests`, `beats_per_request`, plus per-side fixed cycles when `fixed_from` is named; at a spot with a consumer term `out_bytes` (or `out_beats`); with a banked profile `row_hits` and `bank_activations` (busiest bank), and `bank_busy_cycles` for `_banks2` | `profile` (`axi3_hbm_pc_256`) or `--spot`, `in_flight`, `fixed_cycles` (`0`), `fixed_from`, `fixed_cycles_candidate`, `fixed_cycles_baseline`, `clock_mhz`, `op_bytes`, `out_bytes`, `local_requests`, `bank_activations`, `bank_busy` (each with a `base_` twin) | `cycles`, `time_us`, `port_efficiency`, `speedup`, `speedup_no_fixed`, `fixed_share`; at a spot also `bus_bytes`, `spot_requests`, the bands |
| `end_to_end_share` | `speedup` (and `_low`/`_high` band) of an upstream projection | `share` (or `share_low` / `share_high`) | `end_to_end_speedup`, `time_saved` |
| `area_overhead` | Chosen cost `metric` (`area_um2` default, or `lut`, ...) | `ref_area`, `ref_name`, `metric` | `overhead`, `delta_overhead` |

### How inputs bind & what a projection record stores

1. **Pairing:** `ok` candidate records carrying the model's key metric are paired with
   baselines via `results.vs_baseline` (same study, harness, workload, tier, and `params`).
2. **Best evidence:** Across multiple tiers or re-runs at a point, a candidate paired with a
   baseline beats an unpaired one, then measured beats estimated, higher tier (`fpga` >
   `sim_rtl` > `model`) wins, and latest record wins ties.
3. **Banked profiles (`axi3_hbm_pc_256_banks*`):** need each side's row-locality count
   (`local_requests`, record metric `row_hits`) and the row openings of the **busiest** bank
   (`bank_activations`, record metric `bank_activations`); a point without them is refused.
   The simulator's `activations` counter counts openings in every bank and is not read for
   this input.
4. **Per-side fixed cycles (`request_pricing`):** Non-overlapped startup latency (such as a
   top-`K` histogram pass before the first column read) is bound per side via
   `--set fixed_from=preamble_cycles` (or `fixed_cycles_candidate` / `fixed_cycles_baseline`);
   `speedup_no_fixed` vs `speedup` shows how much fixed overhead erodes the memory speedup.
5. **Record fields (`contracts/results.md`):** Written with `link: "projection"`,
   `tier: "projection"`, `estimated: true`; `artifacts` cites `record:<id>` for every input
   record; consumed metrics are echoed as `in_<name>` and stated inputs as `assumed_<name>`;
   `tools.projection_label` keeps runs with different assumptions distinct. Private input
   records are refused in an open study.

### Before any hardware: a stated request list (`request_pricing --requests`)

A study whose golden model gives the requests of one job (pages of a paged-attention
fetch, say) can price them before a unit exists:

```bash
asp project request_pricing --requests model/req_s0.json --requests model/req_s1.json \
    --set profile=axi3_hbm_pc_256_banks2 --param T=16 --param BITS=4 --variant page-read
asp project request_pricing --requests model/dense.json --role baseline \
    --set profile=axi3_hbm_pc_256_banks2 --param T=16 --param BITS=4
```

Each file is a JSON list of `[address, beats]` in issue order (one job; several files are
several draws of one job, and the record carries their mean). The list is priced as
`hbm_pricing.price_port` prices one port (the length mix; for a banked profile the row
hits, the busiest bank's activations and, with `row_open`, its busy cycles). The record is
`link: behaviour`, `tier: model`, `estimated: true`, metrics `cycles`, `port_efficiency`,
`requests`, `beats_per_request`, `bytes_read`, `tools.estimator = hbm_pricing` and
`tools.profile` (no `params.memory`: results.md); `--param` sets its point, `--role`,
`--variant` and `--workload` its labels, and the request files inside the study are its
`artifacts`. The same baseline list recorded with `--role baseline` at the candidate's
params pairs with it. Stated counts with no record carrying `requests` (`--set
requests=3 --set beats_per_request=11`) are priced the same way, the stated values recorded
as `assumed_<name>`; when a record carries `requests`, stated values feed a projection as
before.

## 2. Landing-spot definitions (`agentsparse/project/spots/*.toml`)

Each spot is a declarative TOML file (`agentsparse/project/spots/<name>.toml`, documented in
[`docs/landing-spots/README.md`](landing-spots/README.md) with literature profiles under
[`docs/landing-spots/profiles/`](landing-spots/profiles/)) specifying `status` (`reference` or
`provisional`), `scope`, `harness`, `profile`, `request_bytes_kind`, `ordering`,
`backpressure`, `not_modelled`, `[coefficients.<name>]` tables, and `[[difference]]` checklist
rows. `request_bytes_kind` says what `request_bytes` is at that place: `"atom"`, a fixed fetch
unit (a DRAM transaction, a 64 B line; a shorter read is rounded up to it on the port), or
`"max"`, an upper limit (an AXI burst of 1 to 16 beats, a TMA request of up to one 128 B line
answered in 32 B sectors; a shorter request moves only its own bytes). It is stated per spot,
never inferred from `status`.

```toml
[coefficients.in_flight]
value = 64            # nominal
low = 16              # required for status = "unknown"; low <= value <= high
high = 256
unit = "count"
status = "unknown"    # documented | measured | inferred | unknown
source = "nvidia_tma.md §4 and §7 (... SIMFA Table II [I])"
range = "nominal: SIMFA's surrogate; low/high: 4x either side, an assumption"
measure = "E2/E3: outstanding-operation limit"
```

| Coefficient | Units | Pricing term |
|---|---|---|
| `clock_mhz` *(req)* | `MHz` | Converts cycle coefficients; prices the unit's fixed cycles |
| `request_bytes` *(req)* | `bytes` | Splits each harness burst into `max(1, ceil(bytes / request_bytes))` spot requests; with `request_bytes_kind = "atom"` the port moves `bus_bytes = max(bytes, spot_requests * request_bytes)` |
| `bandwidth` *(req)* | `GB/s`, `B/cycle` | Port bound: `bus_bytes / bandwidth` (`bus_bytes` = bytes read when `request_bytes_kind = "max"`) |
| `residual` | `fraction` | Multiplies memory time by `(1 + residual)` (refresh/page losses) |
| `latency`, `in_flight` | `ns`/`cycles`; `count` | Occupancy bound: `spot_requests * latency / in_flight` |
| `request_issue` | `ns`, `cycles` | Serial request issue: `spot_requests * request_issue` |
| `op_issue`, `op_latency`, `ops_in_flight`, `op_max_bytes` | `ns`/`cycles`; `count`; `bytes` | Software copy/descriptor issue and occupancy (`op_bytes` / `base_op_bytes`) |
| `consumer_bandwidth` | `GB/s`, `B/cycle` | Consumer delivery bound: `out_bytes / consumer_bandwidth`. `out_bytes` / `base_out_bytes` are stated (`--set`) or derived from a record's `out_beats` (times `OUT_W / 8`, else `OUT_BEATS x BEAT_W / 8`). Both sides must have one or neither: a pair where only one side resolves `out_bytes` is refused. With neither, the term is priced on the bytes read (correct only for a unit whose output equals its input) and the note says so |
| `job_*` | `ns`, `us`, `cycles` | Non-overlapped per-job setup/offload/link latency |

Per side in cycles of `clock_mhz`:

```text
cycles = max(port, occupancy, request_issue, op_issue, op_occupancy, consumer)
         * (1 + residual) + sum(job_*) + fixed_cycles
```

At `u280_hbm_port`, this reproduces `hbm_pricing` (`axi3_hbm_pc_256`) bit for bit.

## 3. Uncertainty bands & inconclusive verdicts

Every ranged coefficient is evaluated across `{low, value, high}` over the full Cartesian
grid, keeping candidate and baseline at the same grid point:

- **Inconclusive rule:** Whenever `[speedup_low .. speedup_high]` contains `1.0` (including
  endpoints), the record sets `inconclusive: true`, prints `INCONCLUSIVE (do not quote the
  nominal)`, and `dossier.md` suppresses the nominal ratio.
- **Sensitivity ranking:** `tools.spot_band` ranks the three coefficients whose individual
  ranges move `speedup` and `time_us` most — telling the researcher which hardware
  microbenchmark to run next.

## 4. Extending models or spots

- **Adding a Python model:** Register an `agentsparse.project.Model(name, summary, inputs,
  outputs, assumptions, fn)` via `agentsparse.project.register(...)`.
- **Adding or updating a spot:** Edit `agentsparse/project/spots/<name>.toml` citing sections
  of a profile in `docs/landing-spots/profiles/`, then regenerate its Markdown page:
  `asp project spots --spot <name> --markdown > docs/landing-spots/<name>.md` (checked by
  `tests/test_project_spots.py`).
