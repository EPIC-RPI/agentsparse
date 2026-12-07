# Getting started: a study with your own agent

For a co-design researcher with an idea for a hardware unit and a coding agent (Claude Code,
Codex, or similar). You stay in charge of three human gates — the brief, the contract, and
reviewing the final dossier — while every number the agent reports is an auditable record in
`results/records.jsonl`.

## 1. Once per machine

`asp` lives in the conda environment `agentsparse` was installed into (`docs/INSTALL.md`;
clone with `-b next` while development is on `next`). Activate that environment or call `asp`
by its full path:

```bash
conda activate agentsparse                      # or call by path:
<conda prefix>/envs/agentsparse/bin/asp check  # your conda installation's prefix
```

Do not use a login shell's system `python3` (RHEL 8's `/usr/bin/python3` is Python 3.6).

Hardware simulators, synthesis tools, and the GPU evaluator live in separate environments
located through the **site config** (`$AGENTSPARSE_SITE` or `~/.config/agentsparse/site.json`;
see [`docs/site-setup.md`](site-setup.md)):

- **Single-user setup:** `~/.config/agentsparse/site.json` is picked up automatically.
- **Shared lab workstation:** Export `AGENTSPARSE_SITE=/data/agentsparse/site.json` **only**
  if the shared tool environments, OpenROAD flow scripts, and template live under a
  world-traversable path (`/data/...` or `/opt/...`). Paths inside another user's `0700`
  `/home/<user>/` directory will fail with `PermissionError`; otherwise run the `INSTALL.md`
  recipes under your own account (`docs/site-setup.md`).

Run `asp check` to verify. It prints the active `site.json`, FPGA `part`, `template`,
`contracts` directory, every tool a flow step launches, each beside the step or tier it
serves (`verilator`, `cocotb-config`, `make`, `yosys` as `est_fpga (yosys estimate)`,
`vivado`, `xsim`, `g++`, `vitis_hls`, the ASAP7 tools `yosys_asic`, `sta`, `openroad` and
the ORFS checkout, `v++`, `xclbinutil` and `xbutil` for the card, Graphviz `dot`), the S11
formatter (`verible`), the injector's interpreter, the CLI subpackages and, inside a
study, whether its `AGENTS.md` and skills are in step with the package.
*(It does not probe the proof tools `sby`, `z3` and yosys' `read_slang`, which `asp prove`
and lint rules S6, S14 and S15 use: a missing one shows as a gap when those run. It finds
`xbutil` but does not open the card: `xbutil examine` does; see
[`docs/site-setup.md`](site-setup.md).)*

## 2. Create the study

```bash
asp new my-unit --flavor rtl          # rtl is core; --flavor hls is experimental and needs Vitis HLS
cd my-unit && asp next
```

If `site.json` has no `template` key and the template is not cloned beside the framework
(`agentsparse-hw-template` next to `agentsparse`), pass `--template /path/to/agentsparse-hw-template`.
You can choose a harness now (`--harness memory-path`) or after writing the brief via
`asp harness init --harness NAME` ([`docs/harnesses.md`](harnesses.md)).

`asp new` creates a standalone git repository containing `AGENTS.md` (the operating procedure)
and `.claude/skills/` (pointers: the skills' text is served by the package, `asp skill list`
and `asp skill show <name>`; `asp check` reports a study whose copies differ, `asp skill sync`
brings them in step).
Its `.claude/settings.json` allows local `asp` study commands, asks before bitstream builds
(`asp deploy build`), card runs (`asp deploy run`), routed build cost queries (`asp deploy
cost`), GPU evaluations (`asp replay eval`), record retractions (`asp results retract`), and
imports (`asp results import`), and denies direct file edits to `results/records.jsonl` and
generated headers.

## 3. Hand it to your agent

Start your coding agent inside `my-unit/` with your idea in a few sentences and:

> Follow `AGENTS.md`. Interview me for the brief first.

| Phase | Who | Human gate |
|---|---|---|
| **1. Brief** (`brief.md`: six fields + stop tier) | You answer, agent writes | — |
| **2. Contract** (`contract.md`: worked example, ports, assumptions, module & evidence plans) | Agent writes | **You set `Status: **approved** (YYYY-MM-DD, <name>)`** |
| **3. Build & verify** (harness starter, golden model, RTL, testbenches, synthesis, ASAP7) | Agent | — |
| **4. Card or GPU** (`asp deploy build/run`, `asp replay eval`) | Agent | **Only if granted in `brief.md`** |
| **5. Verdict, browser & dossier** (`verdict.md`, `design.html`, `dossier.md`, `audit.md`) | Agent | **You audit `design.html` and `dossier.md`** |

> **Skip projections in a first study.** Landing-spot projections (`asp project`,
> [`docs/project.md`](project.md)) are optional analytical bounds using mostly provisional
> literature ranges. Omit them unless your brief specifically asks a cross-platform transfer
> question; see [`docs/archived.md`](archived.md) for what is core vs experimental.

## 4. What runs where, and how long

Typical wall-clock times on the authors' workstation (64 cores, Alveo U280, one RTX A6000); yours will differ:

| Tier | Link(s) | Tool / environment | Needs licence, card, or GPU? | Typical wall time | Measured or estimated? |
|---|---|---|---|---|---|
| `model` | `function`, `behaviour` | Python (`agentsparse`) | No | `< 2 s` | `function`: measured; `behaviour` (`hbm_pricing`): **always `estimated`** |
| `sim_rtl` | `function`, `behaviour` | Verilator + cocotb (`asparse-hw`) | No | `15–90 s` (operator kernel under cocotb: 1.9–5.3 k cyc/s; `fastsim`: 0.35–0.57 M cyc/s per process, 5.3 M on 16; the memory-path Python model: ~20 k cyc/s) | Measured |
| `est_fpga` | `cost` | Yosys `synth_xilinx` (`asparse-hw`) | No | `2–10 s` | **Always `estimated`** |
| `synth_fpga` | `cost` | Vivado OOC synth | Vendor licence + `vendor` slot | `45–120 s` per point | Measured (OOC) |
| `route_fpga` | `cost` | Vivado OOC place & route (`asp synth --impl`) | Vendor licence + `vendor` slot | `2–6 min` per point | Area/timing measured; `default-activity` power `estimated` |
| `est_hls` | `cost` | Vitis HLS csynth (`--flavor hls`) | Vitis HLS + `vendor` slot | (not measured here) | **Always `estimated`** |
| `sim_c` | `function` | HLS C simulation with `g++` (`--flavor hls`) | No | seconds | Measured |
| `cosim` | `function` | Vitis HLS RTL co-simulation under a no-progress watchdog (`[cosim]`) | Vitis HLS + `vendor` slot | (not measured here) | Measured |
| `formal` | `function` | SymbiYosys + z3 (`asp prove`; `asparse-hw`) | No | seconds to minutes per property file | Proof verdict (`proven`, `counterexample`, `unknown`) |
| `sim_gate` | `function` | Vivado netlist + `xsim` / Verilator (`asp gls`) | Vendor licence + `vendor` slot | `1–4 min` | Measured |
| `synth_asic` | `cost` | Yosys + ABC + OpenSTA on ASAP7 (`asp asic`) | No (`asic` slot; `ora` + `eda-oss`) | `1–5 min` (up to `15–35 min` at ~70k LUT) | **Always `estimated`** (pre-layout, zero wire load) |
| `route_asic` | `cost` | OpenROAD post-route on ASAP7 (`asp asic --route`) | No (`asic` slot; ORFS + FakeRAM) | `5–45 min` per point | Layout area/timing measured; quote `gate:` power (`default-activity` is `estimated`) |
| `fpga` | `behaviour`, `function`, `cost` | Vitis `v++` link + XRT on U280 (`asp deploy`) | **Human gate**, vendor licence + card lock | **Link: ~1.5 h (88–96 min; plan for 2 h)**; `deploy cost`: `3–10 min`; `deploy run`: seconds/point | Measured on hardware |
| `eval` | `accuracy` | PyTorch + `lm-eval` (`tmi` env, `asp replay eval`) | **Human gate**, CUDA GPU | `20–90 s` (TinyLlama 22 layers, `--limit 8`); `5–20 min` (3B long-context) | Measured |
| `projection` | `projection` | `asp project` (`agentsparse`) | No | `< 1 s` | **Always `estimated`** |

### Card procedure (one rule everywhere)

Bitstream links (`asp deploy build`, ~1.5–2 h) and card runs (`asp deploy run`) require
explicit authorization in `brief.md` and `source /opt/xilinx/xrt/setup.sh` in the shell.
Every access to the Alveo U280 is serialized through the host's card lock file (for example
`<workspace>/.card.lock`):

- **`memory-path` and `stream`:** Either pass `asp deploy run --lock <lockfile>` (each point
  runs under `flock`, every wait bounded by `--lock-timeout`, default 600 s), or wrap the
  command in `flock <lockfile>` without `--lock`. Not both: a command whose parent already
  holds a lock it would take stops at once and says so (with `flock <workspace lock>` around
  it, export `ASP_CARD_LOCK_HELD=1` instead).
- **`operator` (`asp deploy run`, `agentsparse.runtime` `backend="card"`, and `tmi eval` on
  `card`):** The runtime session acquires the `flock` in-process for its entire lifetime
  (`lock=True` by default). **Do not** wrap it in an outer `flock` on the same file unless
  `ASP_CARD_LOCK_HELD=1` is exported; a session whose parent holds the lock stops at once.
- **A named lock comes with the workspace lock.** On a host with a workspace lock
  (`$ASP_CARD_LOCK`, the site key `card_lock`, or a `.card.lock` above the checkout), a
  command given another lock file (`asp deploy run --lock F`, `asp xclbin run --lock F`, a
  runtime session's `lock_path`) takes the workspace lock first and then F, so it never runs
  beside the workspace's other card users. On a host
  without one, F alone.
- **`ASP_CARD_LOCK_HELD=1`, one rule everywhere:** the caller holds the workspace lock, so it
  is not taken again; a named lock F is still taken. Only the value `1` counts; any other
  value is ignored.
- **No soft reset:** An AXI burst wedged by buggy RTL hangs the compute unit until card
  reset; always pass `sim_rtl` and `asp harness sim` before touching the card. After a
  call times out on such a bitstream the runtime refuses every later call on the card;
  opening the same bitstream again does not reset the kernel (XRT skips loading the
  xclbin it holds): load another bitstream and then this one, or reset the card.

### GPU & model-evaluation setup

`asp replay eval` invokes `tmi` in the separate `tmi` conda environment, located through the
`"tmi"` key in `site.json` or `$ASP_TMI` (`torch-model-injector/docs/INSTALL.md`). Ungated
development models (`TinyLlama-1.1B`) download or read from `~/.cache/huggingface/`
automatically; gated models (`Llama-3.2-*`) require a one-time `hf auth login`. Check `nvidia-smi`
before launching large sweeps on a shared GPU.

## 5. Glossary

- **Link:** Which question a record gives evidence for — one of five values: `function`,
  `accuracy`, `cost`, `behaviour`, `projection`.
- **Tier:** Which tool produced the record (`model`, `est_fpga`, `est_hls`, `sim_rtl`,
  `sim_c`, `cosim`, `synth_fpga`, `route_fpga`, `sim_gate`, `formal`, `synth_asic`,
  `route_asic`, `fpga`, `eval`, `projection`; `docs/contracts/results.md`).
- **Evidence ladder:** The order in which a study climbs the tiers, cheapest first
  (golden model, simulation, open estimates, then Vivado, ASAP7 and the card), with a
  baseline record beside every candidate at each rung; a question is answered at the
  lowest tier that can answer it, and the brief's stop tier says how high the study may
  climb (`asp skill show evidence-ladder`).
- **Record:** One immutable JSON line in `results/records.jsonl` written by an `asp` tool;
  nothing outside `records.jsonl` counts as a study number.
- **Point & base point:** A configuration of `model/config.py` `PARAMS` (plus `clk_mhz` on
  timed cost records and `memory` on memory-model records). The **base point** is the default
  `PARAMS` dictionary before any `--set` or `--grid` override.
- **Role (`candidate` vs `baseline`):** Whether a record measures your proposed unit or the
  reference it is judged against (either the harness's built-in pass-through/exact unit or a
  dense configuration of your unit declared in `study.toml [baseline] params`).
- **Variant:** Optional label (`--variant NAME`) distinguishing two architectural designs of
  the same unit so one never overwrites the other.
- **Scope (`SCOPE`):** In the `replay` harness, whether cost was measured on the `cell`
  alone, the 16-lane `datapath`, or the full `core` including memories.
- **Memory preset (`params.memory`):** Which calibrated HBM model a simulation or analytical
  run used (`hbm_u280_banks2` by default; `hbm_u280_banks`; `hbm_u280`). Candidates pair only
  with baselines of the same preset.
- **Golden function:** The readable Python/NumPy reference function in `model/` named by a
  hardware module's `Golden:` header tag; the module's testbench checks bit-exact equality
  against it.
- **Harness:** A ready-made wrapper supplying traffic, memory/streams, counters, and a
  fair baseline unit (`memory-path`, `stream`, `operator`, `mem-ctrl`, `replay`, or `none`;
  [`docs/harnesses.md`](harnesses.md)).
- **Coefficient:** A hardware-independent ratio or count measured in a harness (`requests`,
  `beats_per_request`, `port_efficiency`, `preamble_cycles`) that `asp project` can re-price.
- **Landing spot:** The real subsystem the unit is ultimately intended for (e.g. an HBM
  controller, GPU TMA, or CXL expander; [`docs/project.md`](project.md)).
- **Human gate (`approved` vs `approved-by-agent`):** A stop point requiring human sign-off.
  `Status: **approved** (date, name)` in `contract.md` records researcher approval;
  `approved-by-agent` marks an autonomous run whose invented assumptions have **not** been
  signed off by a human.
- **Stale (`†`), dirty (`°`), retracted:** A record is **stale** when an RTL, model, or
  config input it consumed changed since `source.commit`; **dirty** when recorded from an
  uncommitted working tree (`source.dirty: true`); **retracted** when withdrawn via
  `asp results retract` (kept in the file for provenance, excluded from all tables).

## 6. Reviewing the result & next reading

- **How to audit a returned study:** [`docs/reading-a-dossier.md`](reading-a-dossier.md)
  (every mark `~ ‡ ✗ † ° ≠ ·`, `design.html` + `walkthrough.md`, and tier caveats).
- **Hands-on tutorial (about 10 minutes; sections 1–7 need no vendor licence, section 7 being the estimate branch without one; section 8 on runs Vivado `synth_fpga`):**
  [`docs/tutorial/README.md`](tutorial/README.md) builds a saturating adder from `asp new`
  to `dossier.md` and `audit.md`.
