---
name: evidence-ladder
description: Decide which evidence tier answers which question of the brief, climb the tiers cheapest first with a baseline beside every candidate, and know when to stop. Use after the modules simulate bit-exact, whenever choosing what to run next for a question, or when `asp next` points at missing, stale or unpaired records.
---

# The evidence ladder

Each tier answers a different question. A higher tier is better evidence for the *same*
quantity, and costs more. Climb one rung at a time, and only to the brief's stop tier.

| Tier (link) | Answers | Command | Cost here |
|---|---|---|---|
| `model` | does the golden model meet the brief's arithmetic? predicted bytes/requests/cycles | `asp regress --through golden` | seconds |
| `sim_rtl` (hls: `sim_c` for the C model, then `sim_rtl` on the generated RTL in its wrapper) | is the RTL bit-exact against the golden model? cycles per element | `asp regress --through sim_rtl` | about a minute |
| `est_fpga` | rough LUT/FF from yosys, written by the `synth_fpga` step before Vivado runs; always estimated | `asp synth --est` (the estimate alone, no vendor tool, even where Vivado is installed; `asp regress --through est_fpga` runs the regression up to it; `--through synth_fpga` writes it too, then runs Vivado) | seconds |
| `est_hls` (hls only) | Vitis csynth's resource and clock estimate, its latency at the loops' trip-count maximum (`latency_max_cycles`); always estimated, never a Vivado number | `asp regress --through hls` | minutes |
| `synth_fpga` | LUT, FF, DSP, WNS at `[target] clk_mhz`, out of context (hls: Vivado on the generated RTL in its wrapper) | `asp regress --through synth_fpga` or `asp synth` | minutes |
| `route_fpga` | the same after place and route; dynamic power | `asp synth --impl` | minutes |
| `sim_gate` | does the synthesized netlist do what the RTL did? | `asp gls` | minutes |
| `synth_asic` / `route_asic` | ASAP7 area, timing, power (`synth_asic` is always `estimated: true`; `route_asic` layout is measured) | `asp asic` / `asp asic --route --activity gate` | minutes to an hour |
| `sim_rtl` (link `behaviour`) | port efficiency, requests, cycles against the harness baseline | `asp harness sim` (replay: `asp replay run`, link `function`) | minutes |
| `route_fpga` (`params.fit`) | will the kernel (unit with its shell) place and route in the region the platform gives it, how congested, at what clock | `asp fit` | tens of minutes; **required before a link** of a unit of 30k LUT or more |
| `fpga` | on the card: function at scale, real-interface coefficients | `asp deploy build/run` | **gate**, ~1.5–6 h link + seconds/run |
| `eval` | accuracy of the built arithmetic in the model | `asp replay eval` | **gate** (GPU) |
| `projection` | what the coefficients imply at the landing spot | `asp project <model>` | seconds; always estimated |

A unit meant for a shell is not bounded by its out-of-context timing: the engine study's ~100k-LUT unit met 300 MHz out of context, linked at 143 MHz, and 4k LUT later did not route after 5 h 40 min. `asp synth` and `asp lint` print placement warnings (addresses shared by wide LUTRAM buffers, wide nets, the unit's share of the platform region); `asp fit` answers routability before `asp deploy build`, which refuses a large unit without a fit record (`--no-fit-check` overrides, with the reason in `decisions.md`).

The first column is the tier a record carries; behaviour in a harness is the link
`behaviour` at tier `sim_rtl` (in the contract's evidence plan: ``Q2: behaviour at
`sim_rtl` ``).

ASIC power: quote it from simulated switching activity, not the default toggle rates
(`asp asic --route --activity gate` simulates the routed netlist on the testbench's
stimulus; `--dump-activity` names the testbench to dump). Default activity can change the
answer, not just its precision. `asp asic explain` maps the worst paths of a run back to
source lines.

Two checks of the testbench itself, worth running before quoting `sim_rtl`:
`asp mutate` (would the testbench notice a wrong RTL? survivors are listed) and, for a
small combinational module, `asp equiv <module>` (every input).

## Rules while climbing

- **Cheapest first, and stop at the first failure.** `asp regress` already does this; a
  cost number of a design that is not bit-exact is meaningless.
- **One point first.** Get the base point (the contract's defaults) through every planned
  tier before sweeping. Then `asp sweep --grid K=4,8,16 -j 2 --through synth_fpga`.
- **A baseline beside every candidate**, same params, same tier. With `[baseline] params`
  in `study.toml`, `asp sweep` runs it at each point; for one point,
  `asp regress --role baseline --through <tier>` (`asp sweep --through <tier>` too: a
  sweep without it climbs to `synth_fpga`). Check with
  `asp results vs-baseline --metric lut --tier synth_fpga`.
- **No cost baseline in a harness study.** A harness's baseline is a package unit that
  `asp synth` does not cost, so the unit's cost has no same-tier baseline. Say so where the
  cost question is answered: `## Answer: Q<n>` (the question whose plan asks for cost)
  citing the record and saying "no same-tier cost baseline", for example "No same-tier cost
  baseline: the cost is the unit's own (`11c137`)." That, and only that, settles the
  `[baseline]` item of `asp next` (another answer naming a baseline beside the record does
  not).
- **Speed beside cost.** A cost record needs a `cycles_per_elem` or `latency_cycles` record
  at the same point (the top's testbench `report()`).
- **The latest record of a point is the one the dossier reads.** A clock search
  (`asp synth --fmax`) and `asp mutate` are records of their own kind and never become the
  latest measurement of a point (contract `results.md`, *Measurement kinds*). A later run
  of the same command at the same point does: `asp next` flags a latest record that lacks
  a metric the plan asks for.
- **Label alternatives.** Two designs of one unit are `--variant A` and `--variant B`;
  never overwrite one with the other.
- **Commit before every recording run.** A dirty record cannot be traced to a source.
- **After a change, re-run what went stale.** `asp next` counts stale records (an input
  they consumed changed); `asp dossier` lists them.
- **Read the record, not the log.** `asp results table --tier synth_fpga --columns id,role,lut,wns_ns` shows what was
  recorded; quote that, with its id.

## When to stop

- Every question of the brief has a record at its planned tier (the contract's evidence
  plan), with a baseline beside it.
- Or the next rung is above the brief's stop tier, or behind a human gate: stop and say
  so in `verdict.md`; "not answered at `route_fpga` (stop tier `synth_fpga`)" is an
  answer.
- Or a lower tier already answers the question decisively (the design misses timing by
  a wide margin at `synth_fpga`; place and route will not rescue it). Record that
  reasoning in `decisions.md` with the record id.

## Reading the numbers honestly

- `timing n/a` is not "met": the design has no register-to-register path. Time a
  combinational module between registers (the replay harness does this for cells).
- Out-of-context synthesis is optimistic against a full design; ASAP7 pre-layout has no
  wire load. Compare against the baseline at the same tier, not across tiers.
- `estimated: true` stays estimated wherever you quote it.
