---
name: study-contract
description: Write contract.md, the interface contract the researcher approves before any hardware exists - restatement with a hand-checkable example, interface, formats, parameters, invented assumptions, correctness, module plan, evidence plan. Use after the brief is filled, or when `asp next` asks for the contract.
---

# Interface contract: `contract.md`

The contract is where the brief's loose parts become precise and where every guess you
make becomes visible. The researcher approves it; after that it is the yardstick the
hardware, the walkthrough and the dossier are read against. Keep `Status: **draft**`
until they approve.

## Sections (keep the template's headings and their order; section 9 is optional)

1. **Restatement.** The unit in your words, then a worked example small enough to check by
   hand (4 to 8 elements, small widths): inputs, every intermediate value, outputs. This
   example becomes the first golden-model test, verbatim. If you cannot write it, you do
   not understand the unit yet: ask.
2. **Interface.** Every port group: name, width as a parameter expression
   (`DATA_W`, not 16), direction, handshake (`valid`/`ready`, pulse, static config), what
   a transfer means, what reset shows. Name the harness (see `harness-fit`;
   `asp harness describe <name>` prints its ports, parameters, width rules and baseline,
   before its starter exists) and say in one sentence **where the landing spot's real
   interface differs** from the harness's.
3. **Data formats.** Element types (signed? two's complement?), packing into words, lane
   order, byte order, memory layout.
4. **Parameters.** The names as they will be in `model/config.py`, the default point (the
   *base point*: what `asp regress` runs), sweep ranges, derived values, and which are
   shared with the algorithm side (provisional until both sides measured them).
5. **Assumptions invented.** One bullet each, every one marked *provisional*. Include
   traffic assumptions, sizes, rates, rounding, tie-breaking.
6. **Correctness definition.** What bit-exact means here; ties; overflow and saturation;
   what happens on an empty or maximal input. Bit-exact against the golden model is the
   only correctness the hardware tier can show. When the unit must agree with the
   algorithm side's arithmetic (a captured tensor, a quantization both sides use), name
   the shared specification (`spec.json`) and the agreement check
   (`model/check_agreement.py`, run by `asp regress`; the package's `docs/bridge.md`).
7. **Module plan.** One bullet per module, leaf first, each starting with the module name
   in backticks and naming its golden function:
   `` - `abs_mag`: combinational magnitude; golden `model/<unit>.py::magnitude` ``.
   Each module does one thing you can explain in a sentence: a pipeline stage, a counter,
   a memory with its addressing. Split where the design has a seam, not to meet a count
   (there is no module-count target):
   - Each bullet says **library module used, or why none**: `asp lib find <words>`
     searches the library (`asp lib show <module>` for its ports, latency and cost); a
     block the library has is instantiated, not written again. A library cell may have a
     bullet of its own (`` - `asp_fifo` (library, `DEPTH = 8`): ... ``): `asp next` counts it
     as present, never as a module to write.
   - Keep the hierarchy flat (`top -> stage`, plus library modules such as `asp_fifo` /
     `asp_ram_sdp`); do not add wiring-only shells (`*_front`, `*_back`). S10 counts
     statements, not lines: an instance is one however many ports it connects, so a wide
     top fits.
   - Keep a short single-caller combinational helper inside its parent unless it is shared
     or separately equivalence-checked (`asp equiv`).
   - A golden function taken from another study (a kernel's emulator): pin the file in
     `study.toml` `[[depends]]` (`asp depends pin` prints the block; study contract) and
     name its vendored copy under `model/`, never the other study's working tree.
   `asp next` reads this list and tells you which module is missing. It reads the
   backticked name each bullet starts with; a bullet without one (a note, a module the
   plan removed and keeps as history) names no module.
8. **Evidence plan.** One entry per question of the brief, in this form (the dossier and
   `asp next` parse it):

   ```
   - Q1: cost at `synth_fpga`, metrics `lut`, `ff`, `wns_ns`, at N = 16; baseline: <what>; expected: <a quantity>.
   - Q2: function at `sim_rtl`, metrics `bit_exact`, `cycles_per_elem`; baseline: ...; expected: 1.0 cycles/elem.
   ```

   - **Link word**: `function`, `accuracy`, `cost`, `behaviour` or `projection`. The error
     of an approximate unit over its own inputs (error rate, mean or worst relative error)
     is `function`; `accuracy` is a model's task accuracy under the unit's arithmetic,
     measured through the injector (tier `eval`, a GPU job).
   - **Tier**: a backticked tier name no higher than the brief's stop tier.
   - **Several kinds of evidence**: write one `link at tier` pair for each, in the order
     that answers the question (the first is the question's link and tier on page one):
     `` - Q2: function at `model`; accuracy at `eval`, metrics `ppl`, ... ``. `asp next`
     asks for every pair and warns about a pair no tool records (`function` at `eval`:
     exhaustive golden tests are `function` at `model`). A link word without "at `tier`"
     is not a pair.
   - **Metrics**: names the tools emit (results contract, "Metric names": `lut`, `ff`,
     `wns_ns`, `fmax_mhz`, `cycles_per_elem`, `latency_cycles`, `bit_exact`; memory-path:
     `bytes_read`, `requests`, `cycles`, `beats_per_request`, `port_efficiency`; stream:
     `in_beats_per_cycle`, `out_beats_per_cycle`, `latency_cycles`; operator:
     `res_requests`, `res_beats_delivered`; mem-ctrl: `lat_mean`, `lat_p95`,
     `row_hit_rate`, `port_efficiency_card`; replay: `mag_bias` beside the error metrics).
     A name no record carries cannot be answered; `asp next` flags it once records exist.
     A clock search (`asp synth --fmax`) and `asp mutate` are records of their own kind
     (results contract, "Kinds and the clock"): they do not replace the run at the target
     clock, so `wns_ns` and `fmax_mhz` of one point can both be named. A mutation survivor's state goes in
     decisions.md as one line per survivor, the survivor as `asp mutate` prints it:
     `- survivor hw/rtl/<m>.sv:<line> [op] `a` -> `b`: justified: <why>` or `: open: <the
     bench gap>` (the bare `<file>:<line>` only when one survivor sits at that line); the
     dossier reads nothing else ("state not recorded").
   - **Negative controls** (a planted fault the checks must catch: a narrowed accumulator,
     a swapped lane): name each by the variant its runs will carry, and declare it in
     `study.toml` (`[[negative_control]] variant = "..."`, `why = "..."`, and `params = {...}`
     for a planted parameter; study contract), so a check's failure on it reads "caught" and
     no failed run or missing baseline is reported for it (package `docs/verification.md`,
     "Declared negative controls").
   - **Points**: write `NAME = value` only for the point the question is answered at (the
     dossier reads it so). Name the baseline in words; `study.toml` declares it.
   - **Expected outcome**: a quantity (cycles, LUTs, bytes, requests), so a measurement
     can contradict it.
9. **Boundary and state** *(optional; contract `brief.md` 1.1).* Worth writing before
   the hardware when the unit is a slice of something larger or reads memories it does
   not own. A contract without it is complete. Three parts:

   ````markdown
   ## 9. Boundary and state

   - **Inside:** the selector (histogram, scan, filter) and N_OUT accumulators.
   - **Outside:** the activation buffer (N_IN bytes, read twice through `act_rd_*`) and
     the weight column RAM; the int8 scales are applied downstream.
   - **Slice:** 16 of the layer's 2,048 output rows (N_OUT = 16).

   ```
   act buffer --> [ topk_select -> mac_lanes ] <-- weight RAM
   ```

   | State | Bits | In |
   |---|---|---|
   | magnitude histogram | `N_BINS * CNT_W` | flip-flops |
   | accumulators | `N_OUT * ACC_W` | flip-flops |
   | index buffer | `K * IDX_W` | `asp_ram_sdp` |

   - **Expectation:** about 3 times the baseline in `ff`, because the histogram is new state.
   ````

   - **Boundary** (`Inside:`, `Outside:`, `Slice:`, an optional box diagram): facts you
     know before any RTL. Page one of the dossier repeats them.
   - **State inventory**: the storage the algorithm implies, each size a formula of the
     `model/config.py` names. It is not a budget: revise it whenever the design changes,
     with a `decisions.md` entry. The tools evaluate it at every recorded cost point and
     put it beside the measured `ff` / `seq_cells` and FPGA memory; a gap over 2x either
     way comes back as a question (audit, `asp next`), never a failure. Answer it in
     `decisions.md` (a flop-mapped array that belongs in `asp_ram_sdp`, a pipeline you
     forgot, a wrong formula).
   - **Expectation** (optional): a prediction against the baseline, shown beside the
     measured ratio. A miss costs nothing; say so in the verdict if it teaches something.

   No logic or area budget and no module count belong here.

## Status line

Exactly one of (contract `brief.md` 1.1):

```
Status: **draft**
Status: **approved** (2026-11-20, by <researcher>)
Status: **approved-by-agent** (2026-11-20, researcher unavailable; pending their review)
```

Anything else ("approved by the agent", "not approved") reads as *status unclear*. You
never write `approved`; that word is the researcher's. Use `approved-by-agent` only when
the researcher cannot be reached and you were told to proceed; when the host's
`site.json` `"authorization"` (or `$ASP_AUTH_MODE`) is `"interactive"`, the default,
`asp next` blocks Phase 5 hardware until a human writes `Status: **approved**`; a host that
sets `"autonomous"` lets `approved-by-agent` pass with a pending-gate notice.

## Before asking for approval

- Run `asp next`: it lists unwritten sections and questions with no evidence-plan entry.
- Re-read section 1's example against section 6's rules: they must agree.
- Commit: `git add contract.md && git commit -m "Contract draft"`.
- In your message to the researcher: the restatement's example, the invented assumptions,
  and the one place you are least sure of.

After approval, a change to the interface, formats or module plan is a contract change:
write a dated `decisions.md` entry and tell the researcher.
