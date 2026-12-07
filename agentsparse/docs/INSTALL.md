# Installation

The repository holds three directories side by side: `agentsparse/` (this framework),
`agentsparse-hw-template/` (the study template `asp new` copies) and
`torch-model-injector/` (model evaluation, optional). The framework finds the other two by
these relative paths (`../agentsparse-hw-template`, `../torch-model-injector`); keep them
side by side.

What a working setup needs:

- **Linux x86-64, conda (or mamba) and a system C++ compiler** (Verilator builds its
  generated C++ model with it).
- **The environment `agentsparse`**: Python 3.11 or newer with this package. `asp` runs
  from here. No hardware tool and no PyTorch.
- **The hardware environment `asparse-hw`**: the open tools the flow launches (step 2).
- **A site file**, `~/.config/agentsparse/site.json`, naming the tools, the FPGA part and
  the template ([site-setup.md](site-setup.md)). `asp check` says what is missing.
- Optional: Vivado/Vitis 2023.2 and an Alveo U280 (the vendor tiers and the card);
  `torch-model-injector` with PyTorch and a CUDA GPU for model evaluation (step 4); TAPA
  and an AutoBridge environment for the multi-SLR floorplan ([floorplan.md](floorplan.md));
  ASAP7 with OpenROAD for ASIC cost ([asic.md](asic.md)).

Below, `<conda>` is your conda installation's prefix (for example the directory miniforge
or miniconda was installed into); `conda activate` works as well as the full paths.

## Steps (from scratch)

```bash
# 1. The framework's environment, from the repository's agentsparse/ directory
cd agentsparse
mamba create -y -n agentsparse python=3.12
<conda>/envs/agentsparse/bin/pip install -e ".[dev]"

# 2. The hardware environment: Verilator, yosys, Verible, Graphviz and make from conda-forge;
#    cocotb, cocotbext-axi, z3 and click from pip; SymbiYosys from source; this package
#    (cocotb benches and the study's model/config.py import agentsparse.flow).
mamba create -y -n asparse-hw -c conda-forge python=3.12 verilator yosys graphviz make \
    verible=0.0_3667_g88d12889
<conda>/envs/asparse-hw/bin/pip install numpy pytest cocotb cocotbext-axi z3-solver click
git clone https://github.com/YosysHQ/sby /tmp/sby && make -C /tmp/sby install PREFIX=<conda>/envs/asparse-hw
<conda>/envs/asparse-hw/bin/pip install -e . --no-deps

# 3. The site file (docs/site-setup.md has a minimal one for a host without vendor tools),
#    then verify: the software-only test tier, about two minutes on eight cores
conda activate agentsparse
asp check
ASP_SLOT_POLICY=forbid python scripts/run_tests.py --tier ci -j 4
ruff check .
```

```bash
# 4. OPTIONAL: model evaluation. This pulls PyTorch and the CUDA libraries (several GB);
#    skip it unless you will run `asp replay eval` or `asp replay emu`.
#    torch-model-injector is not on PyPI; it is the sibling directory. Two parts of it are used:
#    - its torch-free spec parser, by the bridge (`asp bridge check`, reading a study's
#      spec.json), `asp replay run` on a capture, `asp regress --replay` and the
#      regression's agreement step: the sibling directory (or $ASP_INJECTOR) is enough,
#      or `pip install -e ../torch-model-injector --no-deps` (no PyTorch);
#    - its PyTorch part and its `tmi` command, by model evaluation (`asp replay eval`,
#      `asp replay emu`, the injector's golden tests): install the sibling directory
#      with its dependencies (no package index serves it; there is no extra for it).
#    The other `asp` commands run without it.
# <conda>/envs/agentsparse/bin/pip install -e ../torch-model-injector
```

Versions of the reference setup: Python 3.12, Verilator 5.050, cocotb 2.1.0, yosys 0.68,
Verible `v0.0-3667` (older builds format differently and are skipped by `asp lint`),
SymbiYosys 0.70, z3-solver 5.4, click 8.5, cocotbext-axi 0.1.28, Graphviz 14. cocotb 2 needs Verilator 5.036 or newer: a distribution's Verilator is usually
older, and an older one ahead of `asparse-hw` on `PATH` breaks cocotb. SymbiYosys's
installed `sby` script must start with the environment's Python (check its first line).
The `agentsparse` environment's resolved set is locked in `docs/requirements.lock.txt`
(regenerate with `pip list --format=freeze` so conda-forge packages emit version pins rather
than local build-host `file://` URLs); it includes the optional step 4's PyTorch and CUDA
packages.

## Scope of each environment

- **`agentsparse`** carries **no hardware tools** and **no `lm-eval` / `transformers`
  stack**; `numpy` is its only runtime dependency.
- **Hardware simulation, lint, proofs and open synthesis (`asparse-hw`):** Verilator,
  yosys, Verible (lint rule S11), SymbiYosys and z3 (`asp prove`), Graphviz `dot`, cocotb
  and cocotbext-axi (AXI benches). The framework's wrappers find them through the site file
  (`~/.config/agentsparse/site.json` or `$AGENTSPARSE_SITE`; see
  [site-setup.md](site-setup.md)) or `PATH`; `path_prepend` naming this environment's `bin`
  is the simplest form.
- **Model evaluation (`tmi`):** full model perplexity/task evaluation runs in
  `torch-model-injector`'s own `tmi` environment (see
  `../torch-model-injector/docs/INSTALL.md`). `asp replay eval` locates that `tmi`
  executable via the `"tmi"` key in `site.json` or `$ASP_TMI`.
- **Design browser (`asp doc`, [hwdoc.md](hwdoc.md)):** uses `yosys` and Graphviz `dot`
  when available (`tools.dot` in `site.json`, then `PATH`; `asparse-hw` carries both).
  Without `dot` it falls back to a built-in layered layout; no Python package is added.
