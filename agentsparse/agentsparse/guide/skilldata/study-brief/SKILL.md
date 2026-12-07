---
name: study-brief
description: Turn a researcher's loose hardware idea into a filled brief.md (unit, landing spot, workload, baseline, questions, limits). Use at the start of a study, when brief.md still holds the template text, or when `asp next` asks for the brief.
---

# Study brief: from a loose idea to `brief.md`

The brief is the researcher's document; you are taking dictation and asking the questions
they did not think of. Everything later (contract, hardware, evidence plan, dossier
verdict) is built from it, so a vague brief produces a confident answer to the wrong
question.

## 1. Recognise the shape of the idea

Ideas arrive in four shapes (contract `brief.md`). Each leaves different fields open:

| Shape | Example | Usually known | Ask about |
|---|---|---|---|
| Boolean logic / arithmetic | "a multiplier that drops the low partial products" | Unit (as equations) | widths, signedness, where the operands come from, what accuracy loss is acceptable |
| Algorithm + landing spot | "pick the K largest scores before the KV fetch, in the memory controller" | Unit (as pseudocode), Landing spot | stream rates, element formats, what the consumer needs, sizes (N, K) |
| Loose hardware in a host | "a small block in the DMA engine that skips zero rows" | Landing spot | what exactly it computes, its inputs and outputs, what traffic it sees |
| Open design question | "is it worth doing X in hardware at all?" | the question | alternatives to compare (they become variants), what "worth it" means as a number |

## 2. Ask, briefly

Ask at most five questions in one message, each answerable in a line. Prefer questions
whose answer is a number or a choice. Always settle:

- **Unit**: what it computes, as an equation, pseudocode or a small Python function; what
  is fixed and what is open to design. Get one tiny input/output example from them.
- **Questions**: in priority order, each a quantity that a record can answer: "LUTs and
  WNS at 300 MHz for N=16", "cycles per element against the baseline as K varies",
  "perplexity loss at K = N/8". A question that is a ranking ("is it better?") becomes a
  ratio against the baseline.
- **Limits**: the tier to stop at, written as a tier name in backticks (`sim_rtl`, hls
  `cosim`, `synth_fpga`, `route_fpga`, `synth_asic`, `route_asic`, `fpga`, `eval`),
  visibility (open or private), whether
  a bitstream / card run / GPU evaluation is granted, whether the agent may approve the
  contract itself if they cannot be reached, anything not to touch. If ASAP7 is
  out of scope, also set `[target] asic = "none"` in `study.toml`, or the dossier lists
  it as not done.

Landing spot, Workload and Baseline may honestly be `unknown`: write `unknown` (or
`explore`), not a guess. Baseline defaults to the harness baseline; say which.

## 3. Write it

- Keep their words. Quote the idea verbatim at the top of **Unit**; add precision below it.
- Anything you inferred rather than heard is marked `(agent's reading, to confirm)`.
- Questions are a numbered list (`1.`, `2.`); the dossier gives one verdict row each.
- Limits names the stop tier in backticks, for example: "Stop at `synth_fpga`. No
  bitstream, no card, no GPU. Visibility: open." `asp next` reads it and prints what it
  understood: check that line.
- A study the researcher runs in **phases** (golden model and accuracy first, hardware
  later) keeps the study's stop tier in Limits and adds one line for the current phase:
  "Phase: golden model and accuracy, stop at `eval`." `asp next` climbs to the phase's
  tier; moving to the next phase edits only that line, never the rest of their Limits.
  With every planned tier at `model` or `eval`, `asp next` asks for the evaluation points
  and their import, not for the harness and the modules.

If the researcher is not reachable, fill the brief from their idea yourself, mark every
field you had to invent `(agent's reading, to confirm)`, and say so in your next message.
When the idea came in writing (a document, a message), put a `Source:` line under the
title naming it, quote the passages you used, and keep the quote short: the brief is not a
copy of the document.

## 4. Check

Run `asp next`. It must move on to the contract and show the stop tier you meant. Then
commit: `git add brief.md && git commit -m "Brief"`.

## Mistakes seen before

- Questions about the unit's cost only, with no throughput: area without speed is half an
  answer; add "cycles per element" to the same point.
- "Compare with the state of the art" as a baseline: a baseline must be something run in
  the same harness at the same parameters (an exact cell, a pass-through, a dense point
  of the same unit).
- A stop tier above what the host or the gates allow: the card needs the researcher's
  go-ahead in the brief itself.
