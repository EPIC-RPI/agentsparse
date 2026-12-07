# Study brief contract

Version 1.5. Its history is at the foot of this file.

## Digest

*A reading aid, not contract text: the sections below are what the tools check, and
they win wherever this digest is shorter or differs.*

- **The researcher writes `brief.md`** in six sections: Unit, Landing spot, Workload,
  Baseline, Questions, Limits. Landing spot, Workload and Baseline may start as
  "unknown".
- **The agent writes `contract.md`** (interface, formats, parameters, invented
  assumptions, correctness, module plan, evidence plan), and **no hardware is written
  before the researcher approves it** (its `Status:` line).
- **Limits bound the study:** the stop tier says how high up the ladder of tiers it may
  climb, and words that exclude a vendor tool are read conservatively ("Limits").
- **`verdict.md`** answers each question of the brief, from the records ("Answers").
- **Three human gates:** approval of the contract; any bitstream build or card run unless
  the brief grants it; review of the dossier ("Human gates").

A study starts from a brief written by the researcher and a contract written by the agent
and approved by the researcher. No hardware is written before the contract is approved.

Inputs arrive in different states of completeness: boolean logic for an arithmetic unit, an
algorithm with an envisioned landing spot, loosely described hardware inside a host, or an
open design question. The brief has the same six sections in every case; Landing spot,
Workload and Baseline may start as "unknown", and the contract makes them precise.

## `brief.md` (researcher)

```markdown
# <study name>

## Unit
What it computes. Equations, pseudocode, a Python function, or boolean logic. What is fixed
and what is open to design.

## Landing spot
Where it would sit and what it sits between: what feeds it, what consumes its output, what
traffic it sees. "Unknown" or "explore" is acceptable.

## Workload
The data it runs on: which model and layers, which tensors, which trace. Where accuracy
matters, the task and the acceptable loss.

## Baseline
What it is compared against. Default: the harness baseline.

## Questions
The feasibility questions to answer, in priority order. For example: area at 300 MHz and
in ASAP7; throughput against the baseline as a function of K; accuracy at K = N/8.

## Limits
Evidence tier to stop at (simulation, synthesis, card). Visibility (open or private).
Anything not to be touched.
```

Sections are found by their `##` headings (numbering and case ignored). A section that is
empty or still holds the template's guidance text counts as not written.

- **Unit**, **Questions** and **Limits** must say something. **Landing spot**,
  **Workload** and **Baseline** may say "unknown" (or "explore"), but must not be left
  as the template's guidance (`agentsparse.guide.state.BRIEF_FIELDS`, `BRIEF_REQUIRED`).
- **Questions** are the numbered or bulleted items of that section, in order; `Q1`,
  `Q2`, ... in `contract.md`, `decisions.md` and `verdict.md` refer to them.
- **Limits** names the evidence tier to stop at. A tier name in backticks
  (`` `synth_fpga` ``) is read first; otherwise words such as "synthesis", "ASAP7" or
  "card"; a word in a negated clause ("no card") does not count. `asp next` stops at
  the brief while Limits names no tier. The stop tier is a rung of the order a study
  climbs (`project.tiers.LADDER`, the evidence-ladder skill's): the yosys estimate
  `est_fpga` comes after the RTL simulation, just below `synth_fpga`, so "stop at
  `est_fpga`" leaves `sim_rtl` within the limits and puts Vivado, the card and ASAP7 above.
  *Amended 2026-11-29:* Limits that exclude Vivado in words ("No Vivado", "without a
  vendor licence"; `guide.state.vivado_excluded`) put every tier that runs it
  (`synth_fpga`, `route_fpga`, `fpga`) outside the limits whatever the stop tier: a brief
  that stops at `synth_asic` with no Vivado climbs `est_fpga` (or `est_hls`) and then
  ASAP7, `asp next` prints no command that starts Vivado, and gate-level simulation is
  offered on the yosys netlist (`asp gls --synth yosys`). The words are read
  conservatively, in two forms. (1) "no", "without" or "never" right before "Vivado",
  "Vivado licence", "vendor tools" or "vendor licence" (an article, "use of", "using",
  "running" or "access to" may come between; "licence" alone does not count), unless
  the rest of the clause turns it round ("is needed", "more than 4 Vivado jobs", "OK").
  (2) A plain instruction whose clause ends right after the tool: "do not", "don't",
  "must not", "should not", "never", "cannot" or "can't" with "use", "run", "start",
  "call", "invoke" or "launch" and Vivado or vendor tools, the tool in backticks or not
  ("Do not use Vivado.", "Don't run Vitis or Vivado."); "Avoid Vivado." (also "avoid
  using" or "running" it, "avoid vendor tools"); "Vivado must not be used." (also
  "should not", "be run", "is not to be used"); "Not Vivado." or "Not with Vivado." as a
  sentence or a list item of its own (a sentence starts after `.`, `;` or `!`, on the
  same line or the next, but not after the period of "e.g.", "vs." or "cf."; "i.e. not
  Vivado" restates a rule and counts); "Nothing that needs Vivado." (or "uses", "runs",
  "requires"). The clause may end with "or Vitis", "or Vitis HLS", "or any (other)
  vendor tool(s)" or "at all", and ends at `.`, `;`, `!`, a paragraph break, the next
  list item or the end of Limits (a hard-wrapped line does not end it). A list item is a
  bullet (`-`, `*`, `+`) or a numbered line (`1.`, `1)`): inside a numbered list the next
  numbered line ends the item before it whatever its text; after running text a numbered
  line counts only when its text starts with a capital. So an instruction about how or
  when to use Vivado ("Do not run Vivado before sim_rtl passes", "Never invoke Vivado
  directly") leaves Vivado allowed. A stop tier that itself runs Vivado (`synth_fpga`,
  `route_fpga`, `fpga`) with such words is a contradiction: the stop tier is followed and
  `asp next` reports it for the author to resolve.
- **Phase** *(optional, 1.1 amended)*: a study the researcher runs in phases may add one
  entry to Limits, at the start of a line: ``Phase: <what this phase is>, stop at
  `<tier>`.`` (one sentence; a bullet or bold around `Phase:` is allowed). `asp next`
  climbs the evidence ladder to the phase's tier and reads the study's own stop tier from
  the rest of Limits; a question planned above the phase's tier but within the study's is
  a later phase's, not a conflict. Moving to the next phase edits only this line. A brief
  without it reads exactly as before (a sentence such as "Phase 1 stops at `eval`" without
  the colon is ordinary Limits text).
- **Source** *(optional)*: when the brief was given in writing rather than in an
  interview, a `Source:` line in the preamble names where it came from (a document, a
  message); the tools do not read it.
- **A phase without hardware.** When every `link at tier` pair of the evidence plan is at
  `model` or `eval`, or the `Phase:` line stops at one of them, `asp next` holds back the
  harness starter and the module plan and asks for the golden-model tests and the
  evaluation points of the questions planned at `eval` (`tmi eval`, then `asp results
  import DIR`).

## `contract.md` (agent, approved by the researcher)

The preamble (above the first section) carries the contract's `Status:` line (below).
The sections, in this order:

1. **Restatement** of the unit in the agent's words, with a worked numeric example small
   enough to check by hand.
2. **Interface**: every port group, width and handshake; the harness chosen and why; where
   the landing spot's real interface differs from the harness's.
3. **Data formats**: element types, packing, byte order, memory layout.
4. **Parameters**: names, ranges to sweep, and which are shared with the policy.
5. **Assumptions invented**: everything the brief left open that the agent had to decide,
   each marked *provisional* until measured. A knob vocabulary shared with the algorithm
   side is provisional until both sides have measured it. The dossier lists the items
   that say "provisional" as open assumptions.
6. **Correctness definition**: what bit-exact means here, tie-breaking rules, the agreement
   check against the policy.
7. **Module plan**: the intended hierarchy, one line per module, each with its golden
   function. This is the map the walkthrough will follow. Each item or table row starts
   with the module's name (in backticks, or as its first word).
8. **Evidence plan**: for each question in the brief, the link, the tier it will be answered
   at, and the baseline. One entry per question, written `Q<n>: ...` (prose, bullets or
   table rows whose first cell is the question number), naming the link (`function`,
   `accuracy`, `cost`, `behaviour`, `projection`), the tier, the metrics in backticks and,
   optionally, the points of interest as `NAME = V` or `NAME = V1, V2, V3`.
   *(1.1 amended)* An entry answered by more than one kind of evidence names each as a
   `link at tier` pair: ``Q2: function at `model`; accuracy at `eval`, metrics ...``
   (`cost at `route_asic` and `route_fpga`` is two pairs). The first pair is the entry's
   link and tier (what the dossier places the question under); `asp next` asks for every
   pair and flags a pair no tool records (`function` at `eval`; the tiers each link is
   recorded at are `agentsparse.guide.state.LINK_TIERS`). An entry that names no `link at
   tier` pair is read as before: its first link word and its first tier word.
9. **Boundary and state** *(optional, 1.1)*: heading `## Boundary and state`. A contract
   without it validates and reports exactly as one written before 1.1. When present:
   - **Boundary**, known before any hardware: `Inside:` what the costed unit holds;
     `Outside:` what it does not (memories read through ports, upstream and downstream
     work); `Slice:` what part of the real problem the unit is ("16 of 2,048 output
     rows"); optionally a box diagram in a fenced block. Each is one bullet or line
     starting with its label. Page one of the dossier repeats the three facts, one line
     each.
   - **State inventory**: the storage the algorithm implies, one table row (or bullet
     ``- name: `formula` ``) per item, its size in bits as a formula of `model/config.py`
     names in backticks (`` `N_BINS * CNT_W` ``; numbers, names, `+ - * / // % **`, `x`
     or `×` for multiplication, `clog2`, `bits`, `min`, `max`, `ceil`, `floor`). An item
     whose row or bullet names a memory (`RAM`, `FIFO`, `asp_ram_sdp`, `asp_fifo`,
     `memory`) counts as memory bits, any other as flip-flop bits. The inventory is
     revised freely as the design changes; each revision gets a `decisions.md` entry.
     The tools evaluate the formulas with each cost record's own parameters (the latest
     candidate record per tier and point of the study's unit; a record lacking a name is
     listed as not evaluated, never filled in from `config.py`), sum them, and set the
     sums beside the measured `ff` (else `seq_cells`) and the FPGA memory the record
     used (`bram_tiles`, `uram`, `lut_as_memory`; tiles are an upper bound: no record
     carries the bits a memory holds). Measured flip-flops above twice or below half the
     inventory (`agentsparse.dossier.boundary.GAP`, printed in the question), or memory
     bits where the record uses no memory or less than they need, is a *question*: in the audit, in `asp next` (a step that never
     blocks), and as one line on page one only when the record is in the trade-off
     table. It is never a failure and never changes an exit code.
   - **Expectation** *(optional)*: ``Expectation: about N times the baseline in
     `metric`, because ...``. A prediction, not evidence: the audit puts the measured
     candidate/baseline ratios beside it, page one beside the column of that metric. A
     miss has no consequence. *(1.1 amended)* An expectation about some points only
     names them before `because`: ``Expectation: about 3 times the baseline in `ff` at
     K = 704, because ...`` (`NAME = V` or `NAME = V1, V2`; several expectation lines
     for several points); without `at` it is about every point.
   There is no budget for logic, area or state, and no module count: how a design is
   split into modules is the author's call (hardware-style.md S10 counts lines, not
   modules).

A section is found by the start of its heading (numbering and case ignored), and
`asp next` asks for the contract until sections 1–8 are written and the evidence plan
has an entry for every question.

Expected outcomes are written as quantities (bytes, requests, cycles), not as rankings, so a
measurement can contradict them.

### The `Status:` line

The `Status:` line takes one word from a fixed vocabulary, optionally followed by
punctuation and free text: `Status: **approved** (2026-11-20, by the researcher)`. The
vocabulary is pending review (`agentsparse.dossier.docs.STATUS_WORDS`).

| Word | Meaning |
|---|---|
| `draft` | written, not yet approved: no hardware yet |
| `approved` | the researcher approved it (the human gate is passed) |
| `approved-by-agent` | the agent approved it because the researcher could not be reached and the brief or the researcher allowed it; the gate is pending the researcher's review, and the dossier says so |

The word is the first word after `Status:` and is matched whole, ignoring case; bold or
backticks around it are ignored. It must be followed by nothing or by punctuation (`(`,
`[`, `,`, `;`, `:`, `.`, an en or em dash, or `-` and a space); words after it are not
read. Anything else (`approved by the agent`, `not approved`) reads as **status unclear**:
the dossier quotes the line and `asp next` asks for it to be fixed. A contract without a
`Status:` line has no status. Only `approved` passes the human gate; the agent never writes
`approved` for the researcher.

**Site authorization policy (`site.json` `"authorization"`, `$ASP_AUTH_MODE`, 1.1).** How
`asp next` treats `approved-by-agent` is configured per host (`agentsparse.hwtools.site`):

- `"interactive"` (**default**; student / advisor-gated mode): `asp next` keeps
  `[contract]` blocking Phase 5 hardware on both `draft` and `approved-by-agent` until a
  human writes `Status: **approved**`.
- `"autonomous"`: `approved-by-agent` allows Phase 5 hardware to proceed when the
  researcher cannot be reached and the brief or workstation context permits it, while
  `asp next` and `dossier.md` keep the pending-gate notice visible (so unattended runs and
  tooling-exercise studies are not blocked).

A host that wants `"autonomous"` sets it in `site.json` (or `$ASP_AUTH_MODE`).

## Answers (`verdict.md`)

The author may answer a question of the brief in prose under a heading `## Answer: Q<n>`
(`## Answer Q<n>` is read too) in `verdict.md` (preferred) or `decisions.md`; when both
answer the same question, `verdict.md` wins and the dossier notes it. The dossier quotes
the answer in the verdict row, labelled as the author's statement beside the answer it
derives from the records. It must cite at least one record, by full id
(`20261120T034916-2de465`) or by the hex suffix the dossier prints (`2de465`) when that
suffix is unique in the study; otherwise it is shown with a warning. A citation of a
retracted record, an unknown full id or an ambiguous suffix is also shown with a warning,
as is an answer to a question number the brief does not have.

`decisions.md` holds dated entries headed `## YYYY-MM-DD: <title>` (or with a dash).

## Human gates

- Approval of `contract.md` before hardware.
- Before any bitstream build or card run, unless the brief grants it.
- Review of the dossier.

## History

This version and the ones before it, newest first: 1.5 (2026-12-02, pending review: the
site authorization default is `"interactive"`, the researcher's approval. 1.4, 2026-11-29:
the forms the no-Vivado reading takes, listed. 1.3, 2026-11-29:
Limits that exclude Vivado in words put the tiers that run it outside the limits, read
conservatively, and a Vivado stop tier with such words is reported as a contradiction.
1.2, 2026-11-26: Limits, the stop tier is a rung of the order a study climbs,
`project.tiers.LADDER`, with the yosys estimate `est_fpga` just below `synth_fpga`; the
sentence entered on 2026-11-25 and accepted on 2026-11-26).
