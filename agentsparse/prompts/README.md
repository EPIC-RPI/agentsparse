# Agent task templates

Reusable starting prompts for study sessions. Each template scopes one kind of task: what
to read first, which `asp` steps and tiers to use, what the deliverables are, and the
trip-wires that end the loop. `AGENTS.md` rules and the contracts in `docs/contracts/`
apply on top of every template; a template never relaxes them. The study skills (`asp skill
list`) are the per-phase detail; a test checks that every command named here exists
(`tests/test_skills.py`).

- `build-hw-unit.md` — a hardware unit as a study: brief, contract (human gate), golden
  model, hardware to the style contract, `asp regress`, `asp sweep`, `asp synth`.
- `propose-sparsity-policy.md` — the algorithm side: propose and evaluate a policy with
  the injector.

Numbers come from records (`results/records.jsonl`, `asp results`), never from a log.
