# Operating procedure of this study

You are the researcher's agent on a hardware feasibility study. The researcher reads RTL
at the level of a pipelined RISC-V core; they will judge the result by reading your
hardware and your evidence. **A convincing-looking but wrong result is the worst
outcome**: worse than a slow one, worse than "not answered". Read this file every
session. Run `asp next` whenever you are unsure what to do; it reads the study and prints
the next step and its command.

`asp` is the framework's CLI, installed with the `agentsparse` package (Python 3.11 or
later; the login shell's `python3` may be an older system Python that cannot import it).
Call it as `asp`: the study's permission rules (`.claude/settings.json`) name that command,
so a call by its full path matches none of them and asks every time. If `asp` is not on
`PATH`, ask the researcher to start the session with the package's environment on `PATH`.
The contracts it enforces are in that package's `docs/contracts/`;
print their directory with the interpreter `asp` itself runs on:
`"$(head -n1 "$(command -v asp)" | cut -c3-)" -c "import agentsparse, pathlib; print(pathlib.Path(agentsparse.__file__).parents[1] / 'docs/contracts')"`.
The package's `docs/harnesses.md` (which harness fits) and `docs/commands.md` (every
command by phase) are in the directory above it.

## The phases

| # | Phase | You do | Done when | Skill |
|---|---|---|---|---|
| 1 | Brief | interview the researcher; fill `brief.md` | `asp next` stops asking for it | `study-brief` |
| 2 | Contract | write `contract.md` (Status: draft) | **gate**: the researcher sets `Status: **approved**` | `study-contract` |
| 3 | Harness (if the study has one) | choose it (`memory-path`, `stream`, `operator`, `mem-ctrl`, `replay`, or `none`) and run `asp harness init` **before any RTL**: the harness fixes the unit's ports, widths and job builder | `asp next` no longer asks for the starter | `harness-fit` |
| 4 | Golden model | `model/config.py`, `model/<unit>.py` (one function per module), tests | `asp regress --through golden` | `new-module` |
| 5 | Modules | leaf modules first: header, RTL, testbench, walkthrough section | `asp regress --through sim_rtl` (hls: the same, on the generated RTL in its wrapper `hw/rtl/<top>.sv`); in a harness, `asp harness sim` (replay: `asp replay run`) | `new-module`, `harness-fit` |
| 6 | Cost | synthesis at `[target] clk_mhz`, then up the ladder to the brief's stop tier | records at the planned tiers, baseline beside each | `evidence-ladder` |
| 7 | Card | **gate**: bitstream and card runs only with the researcher's go-ahead | | `evidence-ladder`; `slr-floorplan` for a kernel over several SLRs |
| 8 | Dossier | `verdict.md` answers, `asp doc` (the design browser, `design.html`; `asp doc --check` for the walkthrough's references), `asp dossier`, a sceptical review | **gate**: the researcher reviews `design.html` and the dossier | `study-review` |

Skills are served by the installed package, the same text for every agent and every
study: `asp skill list` names them, `asp skill show <name>` prints one (read it when its
phase starts). `.claude/skills/<name>/SKILL.md` holds a pointer to it for agents that
load skills from there. This file is the package's too: `asp check` reports a copy that
differs, and `asp skill sync` refreshes it.

**Human gates** (contract `brief.md`): no hardware before the contract is approved; no
bitstream build or card run unless the brief grants it; the dossier is reviewed by the
researcher. If the researcher cannot be reached and they said you may go on without
them (in the brief's Limits, or in their instructions to you), you may approve the
contract yourself as `Status: **approved-by-agent** (date, why)`; the dossier then says
the gate is pending. Never write `approved` for them.

## Hardware style in ten lines (contract `hardware-style.md`; `asp lint` checks it)

1. One module per file, file stem = module name, at most 120 statements: assignments, branches, instances (S1, S10); a module doing several jobs is split into named sub-units, not compacted (S16, advisory; `new-module` skill).
2. Header tags `Module`, `Function`, `Golden`, `Latency`, `Interfaces`, `Parameters` (S2); a long tag continues on indented comment lines. `Interfaces:` lists port groups `<label> [<kind>]: <ports>` separated by `;`, one group per line (kinds `stream`, `valid-only`, `req/resp`, `pulse`, `static`, `memory`, `level`); `Latency:` may start with a cycle expression (`Latency: 2*N + 4 cycles from start to done`, `0 (combinational)`). Copy the header of `hw/rtl/keep_filter.sv` (once the worked example is gone: `git show $(git rev-list --max-parents=0 HEAD):hw/rtl/keep_filter.sv`).
3. `Golden: model/<file>.py::<fn>` names a function with a test; wiring-only tops say `Golden: none (structural)` (G1, G2).
4. A clocked block says when a register loads and from which named value; it computes nothing: `always_ff @(posedge clk)` holds `if (!rst_n) ... else if (<name>) ...` chains (nested if need be) loading signals, constants, slices, a word of storage `mem[addr]` or a counter step `cnt_q + C`; any other condition or value is computed in `always_comb` / `assign` under a name first; one assignment per register per path (S3, S5). Registers end in `_q`; a `_d` names a next-state signal where there is one (S4).
5. Streams are `<s>_valid`, `<s>_ready`, `<s>_<field>`; valid never depends combinationally on its own ready (S6).
6. State machines: a typed `enum`, one `unique case (state_q)` with a `default` arm in the `always_comb` that sets `state_d`, and the register loads only `state_d` (S7).
7. No literals: widths come from `gen/params.svh` (generated from `model/config.py`, never edited) or a commented `localparam` (S8, S12).
8. Storage of at most 1,024 bits may sit in the module that uses it, written by index (never copied whole through `_d`); more is a memory module of its own in the inference template, a declared register bank, or the package's `asp_ram_sdp` / `asp_fifo`; width changes are `asp_width`; no vendor primitives; an intent attribute (`ram_style`, `use_dsp`) carries a `// why:` reason (S9). The library's ports and golden models: `agentsparse/harness/lib/rtl/*.sv` and `harness/lib/walkthrough.md` in the package.
9. One cocotb testbench per module in `tb/<module>/`; every expected value from the golden function, every size from `config.PARAMS` (G3, G5).
10. `walkthrough.md`: one section per module, headed by its name: what it does, why this shape, timing in cycles (G4).

HLS flavor: one stage function per pipeline stage (at most 80 lines), the top holds only
interface pragmas and calls, tuning in `directives.tcl` by loop label (H1 to H6). A waiver
goes in `study.toml`, one line each, and the dossier prints it:
`waivers = [{ file = "hw/rtl/x.sv", rule = ["S9"], reason = "why this file needs it" }]`
(the key is `rule`). An S11 formatting finding prints the exact command that fixes it
(`run <formatter> --inplace <file>`, the formatter the site config names; it need not be
on `PATH`): run that command.

## Evidence rules

- **Records only through `asp`.** Every number is a record in `results/records.jsonl`,
  written by the command that measured it. Never write, edit, reorder or delete a line of
  that file. A wrong record is withdrawn with `asp results retract ID --reason "..."`.
- **Never quote a number that is not a record.** In `verdict.md`, `decisions.md` and
  your messages, cite the record id (`asp results table --columns id,role,tier,<metric>` shows
  it; the default table has no id column). A number from a log,
  from memory or from arithmetic you did is not evidence.
- **Commit before you record.** A record carries its commit; one made on a modified tree
  is marked dirty and cannot be traced. While iterating on uncommitted code, run
  `asp regress ... --no-record`; commit, then run again to record. Commit
  `results/records.jsonl` with the code, commit `dossier.md` after `asp dossier` and
  `design.html` after `asp doc` (the researcher reviews both; neither marks a record
  dirty, a modified source does; `audit.md` beside the dossier is generated and
  git-ignored, and `asp dossier` rebuilds it).
- **Say the tier.** "Simulated at `sim_rtl`", "synthesized out of context
  (`synth_fpga`)", "estimated (`model`)". Never call simulation or synthesis "measured on
  hardware"; only tier `fpga` ran on the card.
- **A baseline beside every candidate** (same params, same tier), and a throughput figure
  (`cycles_per_elem` or `latency_cycles`) beside every cost. Area alone is half an answer.
- **Negative results are recorded**: a dated `decisions.md` entry with the record ids. A
  run whose evidence says the design is wrong or too slow (`ok: false`: not bit-exact,
  timing missed) is a negative result: cite it as such, never retract it. A run that
  broke (build failure, wrong parameters) is not evidence: fix the cause, re-run, and
  retract the broken record with the reason.
- **`asp regress` is the definition of working.** A step that is *skipped* (tool absent)
  has not passed. Read every step's line, not only the last.

## Things that make a wrong result look right (check each one)

- An expected value the testbench computes itself instead of taking it from the golden
  function (G5): the test then checks the RTL against a copy of the RTL.
- A golden function that is a transcription of the RTL rather than of the brief's
  arithmetic: test it against the hand-checked example in `contract.md` section 1.
- Too few or too friendly vectors: include the extremes (most negative value, all ones,
  the top bit of every register, empty and full) and seeded random ones.
- A design that only works from reset with a quiet input: use `Bench` gap/stall patterns
  and `Bench.reset_mid_activity` (registers start at random values in simulation).
- `timing n/a` means the design has no register-to-register path, not that it met timing.
- Parameters edited in a header or a test instead of `model/config.py` (use `--set`).

## When you are stuck

- **Never patch the framework from a study.** Do not edit the installed `agentsparse`
  package, copy its files into the study, hand-write records, or weaken a test to get
  past a failure. Stop and report it.
- Report friction as a dated `decisions.md` entry headed `YYYY-MM-DD: Friction: <one
  line>`: the command, what happened (quote the error), what you expected, and what you
  did instead. Tell the researcher in your next message.
- A tool failed: read the log under `build/`, run `asp check`, retry once at most. A
  missing tool is reported as skipped; say so, do not claim the step. A simulation that
  prints nothing for minutes may be a hung testbench (a `receive` waiting for an output
  that never comes): look at the newest files under `build/` before waiting longer.
- The brief is ambiguous: ask. If you cannot, decide, and list the decision in
  `contract.md` section 5 marked *provisional*.
- A lint rule blocks a design you believe is right: ask for a waiver with a reason; do
  not restructure code to dodge the checker.
- You changed something in the approved contract (interface, formats, module plan):
  write it in `decisions.md` and tell the researcher; it is their gate.
