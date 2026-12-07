# Installation: the hardware environment `asparse-hw`

Studies made from this template simulate, lint, prove and estimate with open tools that live
in one conda environment, **`asparse-hw`**. `asp` itself runs from the framework's own
environment (`agentsparse`, see `../agentsparse/docs/INSTALL.md`) and finds these tools
through the site config.

**Untested as written.** The steps below were assembled from the environment the authors
use, whose resolved versions are in `docs/environment.lock.yml`; nobody has yet built a
fresh environment from this exact recipe. Report what fails.

## Steps (from scratch)

Run them from this directory (`agentsparse-hw-template/`, beside `agentsparse/`). `$ENV`
is the environment's prefix, for example `"$(conda info --base)/envs/asparse-hw"`.

```bash
# 1. Compiled tools from conda-forge: Verilator, yosys (with yosys-smtbmc), Verible (the
#    S11 formatter of asp lint), Graphviz dot (asp doc), make
mamba create -y -n asparse-hw -c conda-forge --override-channels python=3.12 \
    verilator=5.050 yosys=0.68 verible=0.0_3667_g88d12889 graphviz make
ENV="$(conda info --base)/envs/asparse-hw"

# 2. Python packages into the same env: cocotb (testbenches), z3-solver and click (asp prove
#    through SymbiYosys), cocotbext-axi (benches of the AXI library cells)
"$ENV/bin/pip" install numpy pytest cocotb==2.1.0 z3-solver==5.4.1.0 click \
    cocotbext-axi==0.1.28

# 3. SymbiYosys (sby, used by asp prove) is not on conda-forge or PyPI: install it from
#    source into the env; its first line must name the env's Python
git clone https://github.com/YosysHQ/sby && git -C sby checkout v0.70
make -C sby install PREFIX="$ENV"
head -n1 "$ENV/bin/sby"            # expect: #!<ENV>/bin/python3

# 4. The agentsparse package, hardware side only (editable, no ML dependencies).
#    Cocotb testbenches import agentsparse.flow (Bench, report) and model/config.py
#    imports agentsparse.flow.params, so the package must import in this env too.
"$ENV/bin/pip" install -e ../agentsparse --no-deps
```

Then name this env's `bin` in the site config (`~/.config/agentsparse/site.json`,
`path_prepend`; the framework's `docs/site-setup.md` has the keys, Vivado and Vitis HLS
included). Verify:

```bash
asp check                          # which flow steps this host can run, with versions
asp new /tmp/demo --flavor rtl && cd /tmp/demo && asp regress --through sim_rtl --no-record
```

`asp new` finds this template when it sits beside the framework (`../agentsparse`); the
site key `template` or `--template DIR` override that.

## Versions

The authors' environment: Python 3.12.14, Verilator 5.050, yosys 0.68, Verible
`0.0_3667_g88d12889`, Graphviz 14.1.2, cocotb 2.1.0, cocotbext-axi 0.1.28, z3-solver
5.4.1.0, SymbiYosys v0.70 (from source, so not in the lock file). The resolved environment
is `docs/environment.lock.yml` (regenerate with
`conda env export -p "$ENV" --no-builds`, then drop the `prefix:` line and the editable
`agentsparse` entry).

| Used by | Tools |
|---|---|
| `asp regress` (`sim_rtl`), the cocotb testbenches | Verilator, cocotb, make |
| `asp lint` | Verilator (lint), Verible (`verible-verilog-format`, rule S11), yosys |
| `est_fpga`, `asp gls` | yosys |
| `asp prove` | SymbiYosys, yosys (`yosys-smtbmc`, ABC), z3 (the `smtbmc` engine) |
| `asp doc` | Graphviz `dot` |
| AXI library cells' benches | cocotbext-axi |

A missing tool makes its step SKIPPED (or `asp lint` PARTIAL), never passed; `asp check`
lists what it found.

## Constraints worth knowing

- **cocotb 2.x requires Verilator >= 5.036**: distribution `apt`/`dnf` Verilators are
  typically too old; conda-forge's is current.
- **Verible >= `v0.0-3667`**: older builds format differently and `asp lint` skips them.
- A **system C++ compiler** builds Verilator's generated C++ model (RHEL 8's `g++` 8.5
  works out of the box).
- Simulation runs need this env ahead of any older Verilator install on `PATH`
  (putting an older pinned Verilator such as 5.022 ahead of `asparse-hw` breaks cocotb).
