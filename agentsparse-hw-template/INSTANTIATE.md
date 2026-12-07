# Starting a study from this template

The authoritative checklist. A study that follows it runs under `asp` with no further
setup.

An agent working in the study follows its `AGENTS.md` (the operating procedure: phases,
human gates, style and evidence rules) and the skills (`asp skill show <name>`; the
files in `.claude/skills/` point there); `asp next` prints the next step and its command at
any point. Both are the installed package's text: `asp new` writes them, `asp check`
reports a study whose copies differ and `asp skill sync` refreshes them.

Start the agent's session with `asp` on `PATH` (the environment the package was
installed into activated, or its `bin` first on `PATH`): the study's permission rules
(`.claude/settings.json`) name the command `asp`, so a call by its full path matches none
of them and asks every time. Those rules let read-only and record-writing `asp` commands
run, ask before bitstream builds, card runs, GPU evaluations and record withdrawal, and
forbid editing the records file and the generated headers; they are the researcher's to
change.

## 1. Create it with `asp new`

```bash
asp new <dir> --flavor rtl|hls [--harness NAME] [--name NAME] [--visibility private]
```

The template is found beside the framework (`agentsparse-hw-template/` next to
`agentsparse/`, as in the AgentSparse repository); `--template DIR` or the site config key
`template` (`~/.config/agentsparse/site.json`) override that. Create the study outside the
repository: it becomes a git repository of its own. `asp new` copies the skeleton, keeps
one flavor, fills `[study]` and `[harness]` in `study.toml`, records the template commit in
`decisions.md`, and makes the first commit of a new git repository (`--no-git` to skip).
Do not copy the template by hand and do not copy anything from the `agentsparse` package
into the study: drivers, parsers, headers and Tcl are used from the package by path.

A harness study then gets its starter from the package: `asp harness init [NAME]`
(`--harness NAME` chooses the harness when `study.toml` does not name one yet; the
package's `docs/harnesses.md` says which fits). Do it before writing RTL: the harness fixes
the unit's ports and widths.

- `memory-path`, `stream`, `operator`, `mem-ctrl`: a unit with the harness interface
  (`hw/rtl/<unit>.sv`, a copy of the harness's pass-through or reference unit), its golden
  model with the job builder, its testbench and points file, and `[harness] name`,
  `baseline` and `unit` set. The `memory-path`, `stream` and `operator` starters
  **replace** the worked example and set `[study] top` to the unit (only while `[study] top` is `sparsify_unit`; a changed module is kept with its bench; nothing is removed outside git); after
  `mem-ctrl`'s, remove the example yourself (`asp next` prints the `git rm` command) and
  set `[study] top` to the unit.
- `replay`: a parameterised arithmetic cell (`hw/rtl/<cell>.sv` and its sidecar `.toml`,
  the twin in `model/<cell>.py`, golden tests, the package's cell testbench in
  `tb/<cell>/`, a walkthrough section, a synthetic capture) that **replaces** the
  streaming worked example (removed while unmodified), with `[harness] baseline =
  "mul_exact"`, `cell` and `capture` set; `asp regress`, `asp replay run` and
  `asp replay run --grid T=0,2,4` work at once (the replay harness README in the package).

## 2. Brief and contract before hardware

Fill `brief.md` (unit, landing spot, workload, baseline, questions, limits; skill
`study-brief`). Name the stop tier in Limits in backticks (`` `synth_fpga` ``), so
`asp next` knows when the study is done. The agent
writes `contract.md`: interface, data formats, parameters, invented assumptions (marked
provisional), correctness definition, module plan (one golden function per module), and
evidence plan (skill `study-contract`). **No hardware before the researcher approves the
contract.**

## 3. Replace the worked example, module by module

| Worked example | Your study | Rule |
|---|---|---|
| `model/config.py` `PARAMS`, `derive()` | your parameters; computed widths in `derive()` | the only place a parameter is defined; keep the two `finalize` lines at the bottom (they apply `--set` / `ASP_PARAMS`) |
| `model/sparsify.py`, `model/test_sparsify.py` | `model/<unit>.py`, `model/test_<unit>.py` | one function per module or stage, golden model first |
| rtl: `hw/rtl/<module>.sv` | one module per file, name = file stem | header tags `Module`, `Function`, `Golden`, `Latency`, `Interfaces`, `Parameters`; `always_ff` loads named values under named conditions, `_q` registers (`_d` where a next state exists); synchronous `rst_n`; at most `[style] max_module_statements` statements (120; 200 in a structural top: assignments, branches, instances, not lines) |
| rtl: `tb/<module>/test_<module>.py` | one per module with a golden function | every expected value from the golden function; every size and threshold from `config.PARAMS`; `agentsparse.flow.tb.Bench` for clock, reset and ready/valid streams (seeded gap and stall patterns with `pattern()`, checked against a `Golden-timing` function); `Bench.reset_mid_activity` to show the reset works (registers start random); `report()` for throughput in the top's testbench |
| hls: `hw/hls/sparsify_stages.h` | your stage functions | portable C++ through `hls_compat.h` (from the package); header tags with `Stage:` and `Loops: <label>: II=<n>` |
| hls: `hw/hls/sparsify_hls.{h,cpp}` | your top | interface pragmas and stage calls only; streams `axis` (valid/ready), a free-running unit `ap_ctrl_none`, a called one `ap_ctrl_hs`; memory through `m_axi` |
| hls: `hw/rtl/sparsify_hls.sv`, `hw/fv/sparsify_hls_props.sv`, `tb/sparsify_hls/` | the wrapper of your generated top, its properties, its cocotb testbench | house style; it maps the generated `<top>_gen_<top>` ports (`ap_clk`, `ap_rst_n`, `<s>_TDATA/TVALID/TREADY`) to the house names, so the rtl steps (simulation, `asp prove`, `asp gls`, Vivado, ASAP7) run on the generated RTL |
| hls: `hw/hls/directives.tcl` | your tuning, by loop label | the core stays free of pragmas |
| hls: `model/gen_vectors.py`, `tb/hls/tb_<top>.cpp` | your cases | vectors written by `agentsparse.flow.vectors.write`; the testbench uses `hls_tb.h` (from the package) and prints `TB PASS` only on bit-exact agreement |
| `walkthrough.md` | one section per module, headed by its name | what it does, why this shape, timing in cycles |

`study.toml`: set `[target] clk_mhz` and `part`; list any style waiver under
`[style] waivers` as `{ file = "...", rule = ["S3"], reason = "..." }` (one line each).

## 4. Run it

```bash
asp regress --regen            # once after changing PARAMS: rewrites the generated header
asp regress                    # mirror, golden, lint, simulation, synthesis: the verdict
asp regress --through golden   # cheap iterations stop early
asp regress --set K=32         # one overridden point, in build/K-32/, headers in build/K-32/gen/
asp sweep --grid K=8,32 --grid N=64,1024 -j 2 --through synth_fpga
asp synth --impl               # out-of-context place and route (rtl); --fmax for a clock search
asp results table              # the records
```

Commit `results/records.jsonl` with the code that produced it; `build/` is scratch and is
ignored. Commit the generated reports the researcher reviews, `dossier.md` (after
`asp dossier`) and `design.html` (after `asp doc`), so they can be read without the tools;
neither marks a record dirty. `audit.md` is git-ignored. Record decisions and negative
results in `decisions.md` with the record ids that support them.
