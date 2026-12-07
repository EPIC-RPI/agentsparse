# Task: propose and refine a sparsity policy

**Goal:** find a policy (or a Pareto set of policies) for [MODEL] on [TASKS] that
maximizes [EFFICIENCY METRIC] subject to [ACCURACY BUDGET, e.g. "≤1 pt drop vs
baseline"], as evidence in a study repository.

## Read first
- The study's `AGENTS.md` (*Evidence rules*) and the package's `AGENTS.md` hard rules 3
  (policies are structured objects), 4 (accuracy travels with efficiency), 5 (metrics are
  declared, not invented) and 8 (decisions and negative results are logged).
- The `torch-model-injector` README and `tmi policies` (the Policy contract and the
  registered starting points); `tmi tasks` for the curated tasks and their knobs.

## Loop
1. **Baseline once.** `tmi eval -m [MODEL] -t [TASKS] --baseline --limit N` with no policy.
   Every later comparison is against this run: same model, tasks, limits, dtype.
2. **Estimate before you evaluate.** `agentsparse.estimate` triages candidate configs
   (T0, free) before a GPU evaluation is spent on one. A GPU evaluation needs the
   brief's authorization (`asp replay eval` asks for it; so does any `tmi eval` you run).
3. **Evaluate.** `tmi eval -m [MODEL] -t [TASKS] --spec SPEC [--spec SPEC ...]` (or
   `torch_model_injector.eval.run.evaluate` in-process). Accuracy and the achieved
   efficiency statistics arrive together in each result document; report both, always.
4. **Record.** `asp results import RESULT.json` appends each document's record to the
   study's `results/records.jsonl` (the injector's commit travels with it). Quote numbers
   from `asp results table`, citing record ids, never from the documents or a log.
5. **Refine.** Change one axis at a time (sparsity level, granularity, target scope) and
   write why in `decisions.md`, dated, with the record ids.
6. **Stop** when the accuracy budget binds, improvements plateau for [N] rounds, or a
   trip-wire fires.

## Deliverables
- The policy specs evaluated (JSON, in the study, e.g. `policies/*.json`).
- Their records in `results/records.jsonl` (`asp results import`), the baseline beside
  every candidate (`asp results vs-baseline`).
- `decisions.md`: every change and its reason, negative results included;
  `verdict.md`: the Pareto table and the answer, every number cited by record id.

## Trip-wires
- An evaluation without efficiency statistics: stop, fix the reporting path first.
- Baseline and candidate runs differ in anything but the policy: invalid, redo.
- A new policy *class* is needed (not just a new config): write it as an out-of-tree
  policy loaded with `--policy-path` (`tmi new-policy NAME --kind K` scaffolds one), with
  tests first; it lives with the study, not in the injector's core.
