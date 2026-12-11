# AgentSparse

**AgentSparse** (`asp`) is an experimental, human-orchestrated hardware/algorithm co-design harness for taking an ML or systems idea from Python reference math to **readable, verified SystemVerilog RTL**, **7 nm ASAP7 ASIC & FPGA physical cost**, **hardware-exact PyTorch LLM accuracy**, and **multi-SLR FPGA deployment** — with every number stored in a git-pinned, append-only ledger paired against a baseline.

It is **not** a prompt-to-Verilog API wrapper:
- **Bring your own coding agent** (Claude Code, Codex, Gemini CLI, etc.): `asp` provides deterministic CLI checks, harnesses, formal/mutation verification, and package-served operating procedures (`AGENTS.md` + `asp skill`).
- **Start with open tools only:** RTL generation, AST linting, cocotb simulation, SymbiYosys formal proofs, mutation testing, and interactive HTML design tours run on Linux + conda with **zero vendor licence and no FPGA board**.
- **Human sign-off at the high-leverage boundaries:** humans approve the **brief**, the **interface contract**, any **multi-hour bitstream/card run**, and the generated **evidence dossier**.

![AgentSparse Four-Pillar Overview](docs/assets/00_framework_overview.svg)

---

## The Four Pillars

### 1. Structured RTL Generation
Prevents unreviewable "wall-of-Verilog" output before simulation begins ([`hardware-style.md`](agentsparse/docs/contracts/hardware-style.md)):
- **Spec & Contract Gate:** Every study starts from a 6-field `brief.md`, a human-approved `contract.md`, a single parameter source (`model/config.py` → generated `.svh`/`.h`), and a 1:1 tested Python golden function per module.
- **Structural AST Linting (`asp lint`):** Enforces 20+ rules including `<=120` Verilator AST statements per module (`S10`), single-responsibility advisory checks (`S16`), pure register-loading `always_ff` (`_q`/`_d`), non-combinational `ready`/`valid`, and vetted PULP/`asp` library primitives (`asp lib`).
- **Verified Interactive Docs (`asp doc`):** Compiles netlist-derived schematics, FSM graphs, cocotb waveforms, and guided tours into a single offline `design.html`, with `asp doc --check` verifying walkthrough claims against the actual RTL and records.

![Pillar 1: Structured RTL Generation](docs/assets/01_pillar1_rtl_gen.svg)

### 2. Low-Trust Testing
Treats builder-written testbenches as untrusted ([`verification.md`](agentsparse/docs/verification.md)):
- **Stage 1 — Sim Hardening (`~5s` loop):** Randomizes 2-state initial registers across seeds, injects `0xDEADBEEF` poison on idle stream beats, binds auto-generated port `ready`/`valid` SVA monitors, and runs mandatory boundary/stall `Cases()`.
- **Stage 2 — Four Independent Checks:**
  1. **Mutation Testing (`asp mutate`):** Injects AST faults into RTL and filters functionally equivalent mutants via Yosys induction so weak testbenches fail.
  2. **Corner States (`asp prove` & `asp equiv`):** Unbounded `k`-induction and scoreboard packet tracking in SymbiYosys (guarded against vacuity and out-of-bounds slices) plus exhaustive `2^N` Verilator leaf sweeps.
  3. **Gate-Level Parity (`asp gls`):** Replays test vectors on post-synthesis gate netlists to catch `Sim != Synth` mismatches.
  4. **Adversarial Blind Review (`study-review` skill):** Bundles `RTL + Contract + Records` (`asp results audit-pack`, *no builder chat*) for a clean-context reviewer session that re-runs audit probes independently.

![Pillar 2: Low-Trust Testing](docs/assets/02_pillar2_low_trust_testing.svg)

### 3. Co-Design Evaluation & Provenance Ledger
Evaluates model accuracy, subsystem behavior, and physical cost together ([`torch-model-injector/`](torch-model-injector/README.md), [`harnesses.md`](agentsparse/docs/harnesses.md), [`asic.md`](agentsparse/docs/asic.md)):
- **Hardware-Exact LLM Accuracy (`tmi` + `lm-eval`):** Wraps target HuggingFace/PyTorch layers without model forks, supporting policy/unit integer twins, `INT8` Tensor-Core residual-error tables (`table` and `<=16b` `correction` modes), **automatic Yosys gate-netlist → 32-way bit-sliced CUDA kernels (`bitslice` mode)**, real activation/weight tensor capture (`tmi capture`), and optional live on-card XRT wrappers.
- **Subsystem Behavior (`asp harness`):** Runs candidate and reference baseline inside the identical landing-spot wrapper (`memory-path`, `operator`, `stream`, `replay`, `mem-ctrl`) backed by an Alveo U280-calibrated 16-bank HBM traffic model (**`4.3%` mean error** across 114 silicon runs) and uncertainty-banded projections (`asp project`).
- **Dual FPGA + 7 nm ASIC Costing (`asp synth`, `asp asic`):** Pairs Vivado synthesis/P&R (with shell-timed I/O ports) alongside **7 nm ASAP7 (`Yosys` + `OpenROAD` + `FakeRAM2.0` SRAM macros + post-route gate-VCD dynamic power)** to catch FPGA hard-macro mixing and vectorless power inversions.
- **Append-Only Ledger & Auto-Dossier (`records.jsonl` → `asp dossier`):** Every measurement is written solely by the tool that ran it, pinned to `git SHA`, strictly paired on `(clock, corner, activity, params)`, and compiled into `dossier.md` with automatic staleness (`†`), estimation (`~`), and floorplan-noise (`≈`) flags.

![Pillar 3: Evaluation Tooling](docs/assets/03_pillar3_evaluation.svg)

### 4. Last-Mile FPGA Deployment
Closes the integration gap between standalone verified RTL and multi-SLR Vitis bitstreams ([`export.md`](agentsparse/docs/export.md), [`floorplan.md`](agentsparse/docs/floorplan.md)):
- **Hybrid SV-in-TAPA Packaging (`asp export --wrap tapa`):** Extracts Verilator AST module closures, shifts study macro namespaces (`<STUDY>__`), wraps SystemVerilog streams/EoT tokens inside a TAPA-compatible Verilog-2001 shell, and generates a **Verilated C++ co-simulation task** so `tapa g++` simulates real RTL at C++ thread speed.
- **Pre-Build Deadlock Gate (`asp lint --hls-build`, `asp harness stall`):** Combines HLS schedule lint (`HS1`/`HS2`) with seeded multi-stream Verilator back-pressure, causal input-after-output gating, and multi-call simulation without reset.
- **Memory Plan & Open Multi-SLR Floorplanner (`asp memplan`, `asp floorplan`):** Maps weights/KV across 32 HBM + DDR ports, calibrates true per-region **CLB slice occupancy** and usable Laguna wires from a routed `.dcp`, runs min-max half-SLR **AutoBridge + CBC** bisection, and **rewrites top-level Verilog** to insert pipelined per-SLR/per-task reset trees and SLR relay stations.
- **Safe On-Card Audit (`asp deploy`, `asp xclbin`, `asp bridge system check`):** Enforces RAM-aware build slots (`asp slots`), shell interface-UUID checks, `flock` PCIe card locking, and layer/token parity verification against the Python integer emulator.

![Pillar 4: Deployment Tooling](docs/assets/04_pillar4_deployment.svg)

---

## Quickstart (Open Tools Only — ~10 Minutes)

### 1. Install the Core & Open-Hardware Environments
Full setup instructions (including `~/.config/agentsparse/site.json`) are in **[`agentsparse/docs/INSTALL.md`](agentsparse/docs/INSTALL.md)**. From the root of this repository:

```bash
# 1) Lightweight CLI & flow driver (Python >= 3.11, numpy only)
mamba create -y -n agentsparse python=3.12
conda run -n agentsparse pip install -e "./agentsparse[dev]"

# 2) Open hardware tools: Verilator >= 5.036, Yosys, Verible, cocotb 2, SymbiYosys + Z3
mamba create -y -n asparse-hw -c conda-forge python=3.12 verilator yosys graphviz make \
    verible=0.0_3667_g88d12889
conda run -n asparse-hw pip install numpy pytest cocotb cocotbext-axi z3-solver click
git clone https://github.com/YosysHQ/sby /tmp/sby && \
    make -C /tmp/sby install PREFIX="$(conda info --base)/envs/asparse-hw"
conda run -n asparse-hw pip install -e ./agentsparse --no-deps
```

### 2. Verify Setup & Replay the 1-Minute Tutorial (No Vendor Licence)
```bash
conda activate agentsparse
asp check                                          # reports detected tools & any gaps
agentsparse/docs/tutorial/run.sh /tmp/tut --no-licence
```
Inspect the generated `/tmp/tut/sat-add/dossier.md`, `/tmp/tut/sat-add/design.html`, and `/tmp/tut/transcript.txt` alongside [`agentsparse/docs/tutorial/README.md`](agentsparse/docs/tutorial/README.md).

### 3. Launch a New Study With Your Coding Agent
Studies are standalone git repositories created **outside** this checkout so every ledger record pins an exact study commit:

```bash
asp new ~/studies/my-unit --flavor rtl --harness stream
cd ~/studies/my-unit
asp next                                           # prints current phase & exact next command
```

Open your coding agent (`claude`, `codex`, etc.) inside `~/studies/my-unit` and prompt:
> *"Follow `AGENTS.md`. Interview me for `brief.md` first."*

What `asp new` puts in a study (all shared build/lint/verification machinery stays in the `agentsparse` package, never copied):
```text
my-unit/
├── study.toml             # target part/clock, flavor, harness, baseline, lint waivers
├── AGENTS.md              # agent operating procedure (.claude/skills/ points to `asp skill`)
├── brief.md               # 6-field research question & stop tier (Human Gate 1)
├── contract.md            # interface, timing & verification contract (Human Gate 2)
├── model/                 # config.py (single param source) + 1:1 Python golden + pytest
├── hw/rtl/                # <=120-stmt SV modules + generated hw/rtl/gen/params.svh
├── hw/fv/                 # SymbiYosys formal property modules (bound live in sim too)
├── tb/                    # per-module hardened cocotb benches (no per-study Makefiles)
├── walkthrough.md         # per-module explanation checked by `asp doc --check`
└── results/records.jsonl  # append-only git-pinned measurements -> `asp dossier`
```

---

## Modular Tool Tiers (Install Only What You Need)

`asp check` inspects your host, and any step whose tool is absent reports **`SKIPPED` (exit code `3`, `PASSED WITH GAPS`)** — never a silent pass.

| Capability Tier | Required Tools | Vendor Licence / Hardware Needed? |
|---|---|---|
| **Core RTL, Formal, Mutation & HTML Docs** | `agentsparse` + `asparse-hw` (`Verilator`, `cocotb`, `Yosys`, `Verible`, `SymbiYosys`, `Z3`, `Graphviz`) | **None** (Linux x86-64 + conda) |
| **7 nm ASIC Area, Timing & VCD Power (`asp asic`)** | `OpenROAD-flow-scripts` (ASAP7), `OpenROAD`, `OpenSTA`, `FakeRAM2.0` | **None** (open-source ASIC stack) |
| **LLM Accuracy & GPU Gate Emulation (`tmi`)** | `torch-model-injector` env (`PyTorch`, `lm-eval`, `nvcc` for bit-sliced netlist kernels) | **No EDA licence** (CUDA GPU recommended; CPU works for small sanity runs) |
| **FPGA Synthesis, P&R & Gate-Level Sim** | AMD `Vivado 2023.2` (`xcu280` part) | Vivado licence (no board needed) |
| **HLS Studies & Multi-SLR Floorplanning** | `Vitis HLS 2023.2`, `TAPA`, `AutoBridge` + `CBC` | Vitis HLS (AutoBridge + CBC are open MIT/EPL) |
| **Bitstreams & On-Card Execution** | `Vitis 2023.2`, `XRT`, AMD Alveo U280 | Alveo U280 card |

---

## Worked Study Examples (Browse Without Installing)

Two finished agent-built studies — with briefs, approved contracts, RTL, testbenches, git-pinned `records.jsonl`, verdicts, generated dossiers, and interactive HTML design browsers — live under [`examples/`](examples/README.md):

| Worked Study | Co-Design Question | What the Evidence Shows | Inspect Directly |
|---|---|---|---|
| **[`examples/topk-matvec/`](examples/topk-matvec/README.md)** | Can an exact top-`K` column-select matrix-vector unit keep selector hardware cost flat in `K` on TinyLlama `down_proj`? | Histogram selector holds **2,249–2,264 LUT** (and **2.42–2.43×** dense 7 nm ASAP7 area) flat across `K = 704..1408` vs. `43k–83k` LUT for insertion sort, while needing two activation passes (`~2×` slower in standalone sim; `1.24–1.29×` projected on an HBM port). | [`verdict.md`](examples/topk-matvec/verdict.md) · [`dossier.md`](examples/topk-matvec/dossier.md) · [`contract.md`](examples/topk-matvec/contract.md) · [`design.html`](examples/topk-matvec/design.html) |
| **[`examples/approx-mul/`](examples/approx-mul/README.md)** | Do lower-OR approximate `8×8` multipliers save area/power inside an `int8` LLM MAC array without breaking perplexity? | **Rigorous negative result:** larger than exact `8×8` at every FPGA scope (`93–103` vs. `64` LUT); only datapath-only 7 nm ASAP7 saves **12.4% area / 0.82× gate-activity power** (`+1.09%` perplexity), diluted below `~1%` once core RAMs are included — catching a `>2×` vectorless power illusion. | [`verdict.md`](examples/approx-mul/verdict.md) · [`dossier.md`](examples/approx-mul/dossier.md) · [`contract.md`](examples/approx-mul/contract.md) · [`design.html`](examples/approx-mul/design.html) |

*(Tip: GitHub's web viewer displays `.html` files as source — download `design.html` or open it locally in a browser to click through the interactive guided tour, schematics, and waveforms.)*

*(Beyond single units, these tools were stress-tested end-to-end on a multi-SLR `W4A8` Llama-3.2-1B sparse-attention decode accelerator on an Alveo U280 measured at about `295 MHz` on the card across `16` to `64k` token contexts; its sources and card evidence are a frozen snapshot in [`examples/decode-kernel/`](examples/decode-kernel/README.md) (with design browsers for its [linear engine](examples/decode-kernel/hw/lin4/design.html) and [attention unit](examples/decode-kernel/hw/attn/design.html)), and scope and status are documented in [`agentsparse/docs/ROADMAP.md`](agentsparse/docs/ROADMAP.md#the-decode-kernel).)*

---

## Repository Layout & Documentation Map

Keep the top-level directories side by side (`agentsparse` locates the template and injector by relative path):

| Directory | Purpose | Key Docs |
|---|---|---|
| **[`agentsparse/`](agentsparse/README.md)** | Core `asp` CLI, lint/verification engines, 5 subsystem harnesses, ASAP7 flow, TAPA export, multi-SLR floorplanner, ledger & dossier builder. | [Doc Index](agentsparse/docs/README.md) · [Install](agentsparse/docs/INSTALL.md) · [Getting Started](agentsparse/docs/getting-started.md) · [All Commands](agentsparse/docs/commands.md) · [Contracts](agentsparse/docs/contracts/README.md) |
| **[`agentsparse-hw-template/`](agentsparse-hw-template/README.md)** | Thin study skeleton copied by `asp new` (worked RTL and experimental HLS streaming sparsifier starters). | [Instantiate](agentsparse-hw-template/INSTANTIATE.md) · [Synthesis Notes](agentsparse-hw-template/docs/synthesis.md) |
| **[`torch-model-injector/`](torch-model-injector/README.md)** | `tmi`: restorable PyTorch/HuggingFace module & attention surgery, `INT8` residual-table & bit-sliced gate-netlist CUDA emulation, `lm-eval` runner, and tensor capture. | [CLI Guide](torch-model-injector/docs/CLI.md) · [Netlist Emulation](torch-model-injector/docs/NETLIST_EMULATION.md) · [Streaming & Unit-in-Loop](torch-model-injector/docs/STREAMING.md) |
| **[`examples/`](examples/README.md)** | Two complete, auditable studies (`topk-matvec` and `approx-mul`) with full record trails, dossiers, and captured TinyLlama tensors, and a frozen snapshot of the Llama-3.2-1B decode kernel with its card evidence. | [`topk-matvec`](examples/topk-matvec/README.md) · [`approx-mul`](examples/approx-mul/README.md) · [`decode-kernel`](examples/decode-kernel/README.md) |

---

## How This Was Built & How Far to Trust It

The code, tests, baselines, and documentation in this repository were **written by AI coding agents, directed and reviewed by human researchers** (EPIC Lab, Rensselaer Polytechnic Institute). This is **experimental research tooling** built around our group's hardware setup (Alveo U280, Vivado/Vitis 2023.2, ASAP7/OpenROAD), not a commercial EDA product:

- **What is independently checked:** Changes to hardware, runtime, and evidence code undergo blind review in a clean agent session; fresh agents walked the clean-clone onboarding and end-to-end studies; studies enforce declared negative controls (planted faults that must fail a check passing on the unmodified design); and the U280 HBM simulation (`4.3%` mean error) was checked directly against silicon. The decode-kernel card runs matched their references bit for bit on the compared fields; that evidence is not yet independently audited ([limits](examples/decode-kernel/docs/limits.md)).
- **Known limits:** Interfaces will evolve; analytical landing-spot projections outside `u280_hbm_port` use provisional literature coefficients; and composed multi-study TAPA kernels currently rely on study-level build scripts outside `asp regress`. Read every claim alongside its record ID and evidence tier — full status and known weak spots are tracked in **[`agentsparse/docs/ROADMAP.md`](agentsparse/docs/ROADMAP.md)**.

---

## Citing & Licence

If you use AgentSparse in academic work, please cite [`CITATION.cff`](CITATION.cff) (paper reference to be added).

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Vendored third-party hardware cells retain their upstream licences (`SHL-0.51`, `MIT`; see [`THIRD_PARTY.md`](agentsparse/agentsparse/harness/lib/third_party/THIRD_PARTY.md) and per-directory notices).
