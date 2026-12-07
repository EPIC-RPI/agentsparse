# agentsparse-hw-template

The **thin study skeleton** that `asp new` copies. A study holds only what is unique to
it; the regression driver, report parsers, lint, cocotb Makefile fragment, HLS
compatibility header and Vitis/Vivado Tcl are **called from the installed `agentsparse`
package**, never copied (contract `docs/contracts/study.md` in that package). A fix to the
shared machinery therefore reaches every study at once.

This directory sits beside the framework (`../agentsparse/`) in the AgentSparse
repository. The code and documents are AI-generated and human-orchestrated, and the
release is experimental: the framework's README (`../agentsparse/README.md`) says how it
was made and what that means for what you can rely on.

```bash
asp new my-unit --flavor rtl        # rtl is core; --flavor hls is experimental and needs Vitis HLS
cd my-unit && asp next              # the study's next step and its command
asp regress --through sim_rtl       # the worked example: must end with REGRESS PASSED
```

`asp new` finds this template when it sits beside the framework, as it does in this
repository; `--template DIR` or the site config key `template` (`~/.config/agentsparse/site.json`)
override that. A study is a git repository of its own: create it outside this
repository.

Starting a unit: [`INSTANTIATE.md`](INSTANTIATE.md). The open tools the flow calls:
[`docs/INSTALL.md`](docs/INSTALL.md). Choosing a harness and the commands by phase:
`docs/harnesses.md` and `docs/commands.md` in the `agentsparse` package. Reading the
numbers: [`docs/synthesis.md`](docs/synthesis.md). Why the template looks as it does:
[`docs/decisions.md`](docs/decisions.md).

## What a study gets

```
study.toml         name, visibility, flavor, top, target clock and part, harness, waivers
AGENTS.md          the operating procedure an agent follows; .claude/ holds its skills
brief.md           the researcher's request (stub)
contract.md        the interface contract the agent writes and the researcher approves (stub)
walkthrough.md     the hardware explained, one section per module
decisions.md       dated, append-only; asp new writes the first entry (template commit)
model/config.py    PARAMS (+ derive() for computed widths); the only place a parameter lives
model/sparsify.py  golden model: one function per hardware module or stage
model/test_*.py    tests of the golden model
model/gen_vectors.py   (hls) golden vectors for the C testbench
hw/rtl/*.sv        (rtl) one module per file; hw/rtl/gen/params.svh generated
hw/hls/            (hls) stage functions, top with interface pragmas only, directives.tcl;
                   hw/hls/gen/params.h generated
tb/<module>/       (rtl) one cocotb testbench per module, no Makefile
tb/hls/            (hls) the C testbench
results/records.jsonl  evidence, written by asp; committed
LICENSE            a copy of this template's licence (Apache-2.0)
```

## The worked examples

Both implement a streaming threshold sparsifier (zero every element whose magnitude is
below a threshold, flag and count survivors), written to the understandable-hardware
contract (`hardware-style.md`): module header tags, clocked blocks that load named values
under named conditions (`_q` registers, `_d` where a next state exists), a golden function
and a test per module, a walkthrough section per module. They are what a study copies.

- **rtl:** `abs_mag` (combinational magnitude) inside `keep_filter` (one registered
  ready/valid stage), `kept_counter` (observes the output stream), `sparsify_unit`
  (wiring). Each has its own testbench; the top's measures throughput through
  `agentsparse.flow.tb.report`. Runs to `sim_rtl` and the yosys estimate with open tools
  only. Measured on the authors' host (not recorded here, unaudited): 1.0 cycles per
  element, 32 LUT / 50 FF, WNS +2.627 ns at 300 MHz (Vivado 2023.2 out-of-context,
  xcu280).
- **hls (experimental):** the same stream unit in C++: stage functions `magnitude` and
  `keep_filter` in `hw/hls/sparsify_stages.h`, the top `sparsify_hls.cpp` with interface
  pragmas only (free-running, `axis` streams), tuning in `directives.tcl`; the
  hand-written wrapper `hw/rtl/sparsify_hls.sv` gives the generated RTL the rtl flavor's
  ports, so its cocotb testbench, `asp prove`, `asp gls`, Vivado and ASAP7 run on the
  generated RTL. Measured on the authors' host (Vitis HLS 2023.2.2, Vivado 2023.2,
  xcu280; not recorded here, unaudited): csynth 147 LUT / 35 FF; Vivado out-of-context
  64 LUT / 108 FF, WNS +1.504 ns at 300 MHz; 1.0039 cycles per element in simulation;
  proven at the unit boundary.

  **Known gaps.** Everything after the C model needs Vitis HLS: without it,
  `asp regress --through sim_c` passes (g++) and `--through sim_rtl` fails for lack of
  generated RTL. The example does not pass Vitis' co-simulation (the free-running top
  still holds its last output word when the simulation ends), so `study.toml` leaves
  `[cosim]` commented out. Details: [`docs/synthesis.md`](docs/synthesis.md).

## This directory's own checks

`python -m pytest` from this directory (needs the `agentsparse` package importable): the
template manifest names real paths, the committed headers match `model/config.py`, a new
study holds no shared machinery, `asp new` + `asp regress` pass for both flavors
(simulation runs when Verilator and cocotb are present; Vitis only with
`ASP_TEST_VITIS=1`), a fresh study of either flavor passes `asp doc --check`, and the
tracked files hold no host names, home paths or internal identifiers. There is no
workflow file here: in this repository the root workflow runs these checks. Template
flavors and slot manifests that are not part of this release are listed in
`../agentsparse/docs/archived.md`.

## Licence

Apache-2.0 ([`LICENSE`](LICENSE)), Copyright 2026 The AgentSparse Authors; the repository
root's `NOTICE` applies. `asp new` copies this `LICENSE` into every new study.
