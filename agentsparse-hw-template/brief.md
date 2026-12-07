# <study name>

The researcher's request (contract `brief.md` in the agentsparse package). Any field may
start as "unknown"; `contract.md` makes it precise. No hardware is written before the
contract is approved.

Source: (optional) when the brief was given in writing rather than in an interview, where
it came from (a document, a message). Delete this line otherwise.

## Unit
What it computes: equations, pseudocode, a Python function or boolean logic. What is fixed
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
The feasibility questions to answer, in priority order.

## Limits
Evidence tier to stop at (simulation, synthesis, card). Visibility (open or private).
Anything not to be touched. A study run in phases may add one line `Phase: <what this
phase is>, stop at `<tier>`.`; `asp next` then climbs to the phase's tier and reads the
study's stop tier from the rest of Limits.
