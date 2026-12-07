---
name: study-review
description: A sceptical read of a finished (or nearly finished) study before the researcher sees it - every claim in verdict.md traced to a record, baselines paired, stale and dirty records, unresolved references, hardware explained. Use before handing over a dossier, or when asked to review someone else's study.
---

# Sceptical study review

Assume the study is wrong somewhere and find where. The researcher will trust what
survives this review, so a missed problem costs more than a false alarm. Write findings,
not fixes: fix only after listing them.

## 1. Regenerate and read the machine's view

```bash
asp next --all          # open steps: stale, failed, unpaired, unanswered, state questions
asp lint                # rules + advisory notes (logic-free wiring shells)
asp results validate
asp results audit-pack  # Page-1 raw records, unpaired/retracted counts, LOC & checklist
asp doc --check         # walkthrough references and header tags against the design
asp dossier             # then read the dossier's "What was not done" first
```

`asp doc --check` resolves every backticked signal, module and register of
`walkthrough.md` against the elaborated design and checks the header tags; it exits 1 on a
finding. Then write the page the researcher reads beside the walkthrough: `asp doc
--waves` (`design.html`, with each module's testbench as a waveform).

## 2. Every claim traced

For each sentence of `verdict.md` (and the `## Answer: Q<n>` sections) that states a
number or a comparison:

- It cites a record id, and `asp results table --columns id,role,tier,<metric>` shows
  that record with that value.
- The record is `ok: true`, not retracted, not dirty (`source.dirty`), not stale.
- The tier in the sentence is the record's tier; an `estimated` record is called estimated.
- The parameters in the sentence are the record's `params`.
- A comparison ("1.5x the baseline", "fewer LUTs") names a baseline record at the same
  params, clock, memory preset and workload (`gate:` power never divided by
  `default-activity` power). Re-derive Page-1 ratios directly from `asp results audit-pack`
  and check any `≠` unlike-baseline marks; check with `asp results vs-baseline --metric <m>
  --tier <t>`.
- Check the cost boundary: what the costed unit leaves outside (external buffers and
  how often they are read, host scaling or softmax, setup or re-layout writes) and the
  slice it is of the real problem (`N_OUT`, `G` against the full layer). With a contract
  "Boundary and state" section, page one states these; check them against the RTL's
  ports. Every state question of the audit (inventory against measured `ff` /
  `seq_cells`) has an answer in `decisions.md`.
- Check verification scope on `fpga` / `sim_rtl` runs: distinguish full `words_checked`
  from sampled `frames_checked`.
- Any traffic claim (bytes, requests, a transfer ratio): **the dense point equals the
  reference**. At its dense setting the design must read exactly what the dense
  reference reads (ratio 1.0, not 0.992), and the per-operand bytes (keys, values,
  metadata, scales) must sum to the total it reports. Find the record of the dense point
  and check both; an accounting bug shows here first, before any comparison.
- A claim beyond the records ("will scale", "should meet timing at 500 MHz") is labelled
  as an expectation, or removed.

## 3. The function link is real

- Each module's testbench takes expected values from its golden function (no recomputed
  expectations, no pasted constants), and sizes from `config.PARAMS`.
- The golden model's first test is the contract's hand-checked example.
- Vectors include the extremes and seeded random ones; `asp mutate` has no unexplained
  survivors (or the dossier says so).
- The base point the questions are answered at is the one `contract.md` names.

## 4. The hardware is explainable

Pick the largest module. From `walkthrough.md` and `design.html` alone, could a reader who knows a 5-stage
RISC-V pipeline say what each register holds and when the output is valid? Does the
walkthrough's timing match the header's `Latency:` and the measured `latency_cycles`?
Does each module do one explainable thing (a stage, a counter, a memory with its
addressing), or is one doing several, or is one only wiring that a flat top would show?
Is every waiver in `study.toml` justified?

## 5. Documents agree

- Every module of the contract's module plan exists, and nothing else does (or a dated
  `decisions.md` entry says why).
- Contract section 5's provisional assumptions are either measured (cite the record) or
  still listed as provisional in the dossier.
- Paths, record ids and section names referred to in the documents exist.
- The contract's `Status:` is honest: `approved-by-agent` is reported as a pending gate.
- Friction entries in `decisions.md` are mentioned in the hand-over message.

## 6. Report

A list: finding, where (file:line or record id), severity (wrong / unsupported / unclear),
what would fix it. Then fix the wrong and unsupported ones, re-run `asp dossier`, and hand
over with the list of what you did not fix.
