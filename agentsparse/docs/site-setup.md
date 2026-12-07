# Site setup

AgentSparse's hardware and evaluation wrappers never hardcode machine paths. Everything
site-specific lives in one JSON file, read from `$AGENTSPARSE_SITE` or
`~/.config/agentsparse/site.json`:

```json
{
  "tools": {
    "verilator": "<prefix>/envs/asparse-hw/bin/verilator",
    "yosys": "<prefix>/envs/asparse-hw/bin/yosys",
    "cocotb-config": "<prefix>/envs/asparse-hw/bin/cocotb-config",
    "dot": "<prefix>/envs/asparse-hw/bin/dot",
    "verible_format": "<prefix>/envs/asparse-hw/bin/verible-verilog-format",
    "vivado": "/opt/xilinx/Vivado/2023.2/bin/vivado",
    "vitis_hls": "/opt/xilinx/Vitis_HLS/2023.2/bin/vitis_hls",
    "xbutil": "/opt/xilinx/xrt/bin/xbutil",
    "xclbinutil": "/opt/xilinx/xrt/bin/xclbinutil",
    "yosys_asic": "<prefix>/envs/eda-oss/bin/yosys",
    "sta": "<prefix>/envs/ora/bin/sta",
    "openroad": "<prefix>/envs/ora/bin/openroad",
    "netlistsvg": "/optional/path/to/netlistsvg"
  },
  "orfs_root": "<prefix>/OpenROAD-flow-scripts",
  "fakeram_root": "<prefix>/tools/FakeRAM2.0",
  "asap7_lib_dir": "<prefix>/OpenROAD-flow-scripts/flow/platforms/asap7/lib",
  "part": "xcu280-fsvh2892-2L-e",
  "xrt_setup": "/opt/xilinx/xrt/setup.sh",
  "card_lock": "<workspace>/.card.lock",
  "tmi": "<prefix>/envs/tmi/bin/tmi",
  "injector_python": "<prefix>/envs/tmi/bin/python",
  "autobridge_python": "<prefix>/envs/autobridge/bin/python",
  "template": "<prefix>/agentsparse-hw-template",
  "build_root": "/data/<user>/asp-builds",
  "vendor_jobs": 3,
  "asic_jobs": 2,
  "job_slots_dir": "/optional/shared/asp-vendor-jobs/slots",
  "path_prepend": ["<prefix>/envs/asparse-hw/bin"],
  "env": {}
}
```

*(Retired optional keys `bambu` and `firesim_root` are documented in
[archived.md](archived.md); no active study flow uses them.)*

A host with open tools only (no Vivado, no card) needs much less. This is enough for the
tutorial's no-licence branch, lint, simulation, proofs and the design browser:

```json
{
  "tools": {
    "verilator": "<prefix>/envs/asparse-hw/bin/verilator",
    "yosys": "<prefix>/envs/asparse-hw/bin/yosys",
    "cocotb-config": "<prefix>/envs/asparse-hw/bin/cocotb-config",
    "dot": "<prefix>/envs/asparse-hw/bin/dot",
    "verible_format": "<prefix>/envs/asparse-hw/bin/verible-verilog-format"
  },
  "part": "xcu280-fsvh2892-2L-e",
  "template": "<repository>/agentsparse-hw-template",
  "path_prepend": ["<prefix>/envs/asparse-hw/bin"]
}
```

Key notes:

- Anything not listed under `tools` falls back to `$PATH`, with `path_prepend` ahead of it.
  `path_prepend` and `env` are applied to every subprocess the wrappers spawn (`make`,
  cocotb, yosys, Vivado, Vitis HLS, OpenROAD), so cocotb's Makefile finds the configured
  Verilator even when a login shell's `PATH` points elsewhere.
- `part` is the FPGA part Vivado targets when a study sets `[target] part = "site"`.
- `card_lock` is the file every card user `flock`s. A card session takes
  `$ASP_CARD_LOCK`, else this key, else the `.card.lock` of the nearest directory above the
  agentsparse checkout that has one; with none of them it refuses to start (it never makes
  up a private lock).
- `template` is the `agentsparse-hw-template` checkout `asp new` copies when `--template`
  is omitted. Without it, `asp new` uses the `agentsparse-hw-template` directory beside the
  framework's (`agentsparse`) when there is one, and says so.
- `authorization` (overridden by `$ASP_AUTH_MODE`) is the contract gate: `"interactive"`,
  the default, lets no hardware be written before the researcher sets `Status: approved`;
  `"autonomous"` is a site's choice to let `approved-by-agent` pass, with the gate shown as
  pending (contract `brief.md`).
- `tmi` (overridden by `$ASP_TMI`) points `asp replay eval` to the `torch-model-injector`
  CLI inside its GPU environment (`tmi`).
- `autobridge_python` (overridden by `$ASP_AUTOBRIDGE_PYTHON` and `asp floorplan solve
  --autobridge`), optional: the interpreter of an environment holding AutoBridge (MIT) and
  python-mip (the open CBC solver), which `asp floorplan solve` runs (docs/floorplan.md).
  TAPA, for packing a rewritten work directory, is `tools.tapa` or `tapa` on the path.
- `build_root`, optional: the host's directory for study builds. A study whose
  `study.toml` has no `[build] dir`, run where `ASP_BUILD_DIR` is not set, builds under
  `<build_root>/<study directory>-<8 hex of its path>` (one directory per checkout) instead
  of `<study>/build`, so no study carries a host path and a forgotten variable does not fill
  the root disk. `[build] dir` and `ASP_BUILD_DIR` still win. The package's
  own test suite ignores it (`ASP_NO_SITE_BUILD_ROOT=1`, set by its conftest). Contract
  `study.md`, "Build directory". A study needs no `[build] dir` on a
  host whose site file sets it.
- `injector_python` (overridden by `$ASP_INJECTOR_PYTHON`), optional: the interpreter of
  the injector's environment. A golden test of `asp regress --through golden` that the
  study's interpreter skips (typically the agreement test with the policy, which needs
  `torch_model_injector`) runs again with it, `model/` and the agentsparse package on its
  `PYTHONPATH`; the golden record then says so (`tools.injector_python`). Without the key a
  skipped test stays skipped: the step line, the `REGRESS` verdict (`WITH GAPS`) and
  `asp next` name it with its reason, and the record carries `skipped` and
  `tools.skipped_tests`. `asp check` says whether the key is set. A study that is run on
  hosts without that environment may declare such a test in `study.toml`
  (`[golden] expected_skips = { "model/test_x.py::test_name" = "why" }`): its skip is then named on the step and verdict lines (`expected
  environment gaps`) and in the record (`tools.expected_skips`) but makes no gap, and
  `asp next` leaves it out; any other skipped test is still a gap. With the key set the
  test runs, declared or not.
- `orfs_root` and `fakeram_root` configure the study-level ASAP7 ASIC flow (`asp asic`;
  see [asic.md](asic.md)). The standalone pre-layout helper `hwtools.synth.asap7_sta` (the
  replay harness's `synth_asic` step) reads the same platform: `orfs_root`, or
  `asap7_lib_dir` (its `platforms/asap7/lib`) when there is no `orfs_root`. It builds its
  own merged mapping library for the corner it runs at into the build directory.
  `asap7_merged_lib` is no longer read: it pointed at an ORFS example's merge, made at
  ORFS's default corner (FF), so the helper mapped at FF while it timed at TT.
- `tools.netlistsvg` (plus optional `tools.netlistsvg_skin`) enables optional external SVG
  export in `asp doc --export-dir`; nothing is bundled or required.
- **Two Yosys entries (`yosys` vs `yosys_asic`):** `tools.yosys` (0.68 in `asparse-hw`)
  drives FPGA estimates (`est_fpga`), `asp doc`, and verification (`mutate`, `equiv`,
  `gls`). `tools.yosys_asic` lets a host pin an ORFS-matched Yosys build (e.g. 0.65 in
  `eda-oss`) for ASAP7 liberty mapping without disturbing `asparse-hw`; when omitted,
  ASAP7 falls back to `tools.yosys`.

## Shared-host permissions (`0700` home directories)

On multi-user Linux workstations where user home directories are mode `0700`
(`drwx------`), a `site.json` whose tool, liberty, or template paths point inside one
user's `/home/<user>/...` cannot be traversed by anyone else (`PermissionError` /
`EACCES`), even if `site.json` itself is copied to a shared path.

To share a host setup across a group:

1. Install shared conda environments, `OpenROAD-flow-scripts`, `FakeRAM2.0`,
   `agentsparse-hw-template`, `job_slots_dir`, and `site.json` under a world-traversable
   prefix such as `/data/agentsparse/` or `/opt/agentsparse/`, and point
   `AGENTSPARSE_SITE=/data/agentsparse/site.json`.
2. Otherwise, each user runs the three `docs/INSTALL.md` recipes under their own account
   and keeps their own `~/.config/agentsparse/site.json`.

## Vendor & ASIC job slots

Every Vivado, Vitis HLS, `v++`, and ASAP7 OpenROAD/OpenSTA run acquires a host-wide
`flock` slot (`agentsparse.hwtools.slots`) before launching, bounding concurrent heavy EDA
processes across parallel sweeps and sessions. The kernel releases the `flock` if a
process crashes. The host's size is the site key, read by every process; the environment
variable only lowers one process's share (were it to set the size, a process that
lowered it would queue on the lowest, busiest slot files while the others stood free,
and one that raised it would make slot files beyond the host's limit).

| Variable / `site.json` key | Pool / scope | Default | Meaning |
|---|---|---|---|
| `vendor_jobs` (site) | `vendor` (`slot-<i>`) | `3` | The host's slots for Vivado / Vitis HLS / `v++`: max concurrent jobs of all processes together (`0` disables the limit — **never** use `0` to skip vendor tools) |
| `ASP_VENDOR_JOBS` (environment) | `vendor` | the host's | This process's share: how many of the host's slots it (all its threads) holds at once, never more than the host has; it tries every host slot (`0`: no limit) |
| `asic_jobs` (site) / `ASP_ASIC_JOBS` (environment) | `asic` (`asic-<i>`) | `2` | The same for ASAP7 Yosys+STA / OpenROAD jobs: host size, process share |
| `light_jobs` (site) / `ASP_LIGHT_JOBS` (environment) | `light` (`light-<i>`) | `2` | Short vendor jobs, so they never queue behind an hour of place and route: a Vitis HLS run of C simulation and csynth without co-simulation (`hwtools.slots.job_pool`); host size, process share |
| `light_tools` (site) | which jobs are light | `["vitis_hls csim", "vitis_hls csynth", "vitis_hls csim+csynth"]` | The job names (tool and steps) that take a `light` slot; `[]` sends every job to the `vendor` pool |
| `vivado_timeout_s` (site) / `ASP_VIVADO_TIMEOUT` (environment) / `--timeout-min` (`asp regress`, `asp synth`) | one out-of-context Vivado run | `3600` (synthesis), `10800` (through place and route) | Its wall-clock limit; the clock starts when Vivado starts, never while waiting for a slot |
| `ASP_SLOTS_DIR` / `job_slots_dir` | both pools | `~/.cache/asp-vendor-jobs/slots` | Directory holding `flock` files; point at a shared directory to bound jobs across users |
| `ASP_SLOT_POLICY` | environment | `wait` | `wait` blocks until a slot opens; `failfast` raises `SlotBusyError` immediately if full; `forbid` raises `SlotForbiddenError` before any vendor/ASIC slot is taken (use `forbid` for software-only CI and tests) |
| `ASP_SLOT_WAIT_S` | environment | unlimited | Max seconds `wait` blocks before raising `SlotBusyError` |
| `ASP_SLOT_INHERITED` | environment (set by `asp slots run`) | unset | Pools an ancestor holds for the whole process tree: `asp` commands under it take no slot of them |
| `slot_mem_gb` (site) | every pool | `{"link": 32, "impl": 16, "synth": 8, "hls": 4, "asic": 8}` | The memory (GB) a job of each kind needs; a slot is granted only when `MemAvailable` less what the holders are still owed covers it (keys given replace those defaults one by one) |
| `slot_mem_margin_gb` (site) | every pool | 8, or 10 % of the host if less | The memory (GB) a grant leaves free above the job's need, for load outside the slots (simulations, proofs, yosys, test gates, other sessions); `0` turns it off; need and margin never ask more than 80 % of the host |
| `ASP_SLOT_MEM_GB` (environment) | this process | unset | The memory every job of this process declares instead (`0`: no memory check; the test tiers' private slot directories set `0`) |
| `ASP_LINK_KEEP` (environment, when `asp deploy build` writes its link script) | the link | unset | `all`: keep the whole `_x` of a successful link; by default only the routed checkpoint, the reports, `runme.log` and the instance names stay (`hwtools/linkkeep.py`) |

A slot's file (`hwtools/slots.py` docstring) names its holder while it
is held and is cleared on release; a slot handed to a detached link names the link's
pid (`timeout`, which lives as long as the link, not the parent's pid, which exits
at once), and a message that names an exited pid says which live processes hold the file.
Waiters queue (`<slots dir>/queue/`): the longest waiter gets the next free slot.
`asp deploy build` keeps one slot from packaging to the link. `asp slots` lists holders
and waiters; `asp slots run [--slots N] [--procs P] [--name NAME] -- CMD` holds slot(s)
around a vendor job started outside `asp` (a `tapa -j 8` run: `--procs 8`, and
`--slots` for what it should take from the host).

A slot also stands for **memory**: a link was killed by the
host's out-of-memory killer when another builder's job grew beside it. A job declares a
kind (`link`, `impl`, `synth`, `hls`, `asic`; guessed from the tool's name, `--kind` and
`--mem-gb` on `asp slots run`), its holder line says `mem <N>G <kind>`, and it is
admitted when `MemAvailable` less what every holder is still owed (its declaration less
what its process tree uses now) covers its need; a waiter for memory keeps its place in
the queue, so a link is not starved by a stream of small jobs. `asp slots` prints the
host's memory, what is owed and the figure per kind. The defaults are measured peaks
(Vivado's "Memory (MB): peak"): the U280 operator kernel's link 15.9 GB in implementation,
a large multi-SLR TAPA kernel's link 26.3 GB (its kernel synthesis 11.7 GB alone, four at
once in the link), an out-of-context synthesis of a 66k-LUT unit 4.8 GB. Jobs started outside the
slots are seen only through what they use now.

A grant also leaves a margin (site `slot_mem_margin_gb`; default 8 GB, the
`synth` kind's figure, or 10 % of the host if that is less) above the job's need: a link
was granted with the host nearly full, a yosys process outside the slots grew beside it,
and the out-of-memory killer took the four-hour link. Need and margin never ask more than
80 % of the host (about what an idle host offers), so on a small host the margin never
turns a job that fits into an endless wait. A job that waits for the margin says so and
how to change it (`memory: needs 32 GB and a margin of 8 GB for jobs outside the slots (site
slot_mem_margin_gb; 0 turns it off) ...`); under `failfast` it is refused like any other
short slot. A bad value in the site file is shown by `asp slots`, not a traceback. `asp slots` prints
the margin and, per holder, what it declared, what its process tree uses now and what it is
still owed. The margin bounds what grows outside the slots after a grant only as far as its
size: a job outside them that grows by more can still exhaust the host.

`asp deploy build`'s link keeps, after a successful link, the routed checkpoint
(`_x/link/vivado/vpl/prj/prj.runs/impl_1/*_routed.dcp`), the reports and `runme.log`
beside it, and `_x/link/int/xclbin_orig.xml`, and deletes the rest of `_x` (about 250 MB
kept of 956 MB for an engine study's link; `_x/KEPT.txt` lists what stayed, `link_keep.log` what went).
For a link started outside `asp`, `asp slots run --keep-link DIR -- v++ --link ...` adds
`--save-temps` to the v++ command and prunes `DIR/_x` the same way after a successful run
(a script that runs v++ must pass `--save-temps` itself; without it v++ deletes `_x` and
nothing can be kept).

Cocotb testbenches run under the simulator's Python (`cocotb-config`); `asp regress`
prepends the active `agentsparse` checkout to `PYTHONPATH` automatically.

## Checking the host (`asp check`)

Run `asp check` at the start of a session. It prints the active `site.json`, FPGA `part`,
`template`, `contracts` directory, core flow binaries (`verilator`, `cocotb-config`,
`make`, `yosys` — labelled `est_fpga (yosys estimate)`, the tier it serves —
`vivado`, `g++`, `vitis_hls`), the S11 formatter (`verible_format`), and installed CLI
subpackages.

**What `asp check` does not probe in its summary table:** ASAP7 (`openroad`, `sta`,
`yosys_asic`, `orfs_root`, `fakeram_root`), XRT and the U280 card (`xbutil examine` and
the card lock), the `tmi` GPU environment and CUDA GPU, and Graphviz `dot`. Pass `--json`
(`asp check --json`) or check those paths directly in `site.json` when using those flows.

## An example setup

What the authors ran on, as an example of a working combination; nothing in the tools
depends on it.

| Flow / tier | Environment / location | Notes |
|---|---|---|
| Core CLI & tests (`model`) | conda env `agentsparse` | Python 3.12, `numpy`, `pytest`, `ruff` |
| RTL sim, lint, proofs & FPGA est. (`sim_rtl`, `formal`, `est_fpga`) | conda env `asparse-hw` | Verilator 5.050, cocotb 2.1, yosys 0.68 (with `read_slang` and `yosys-smtbmc`), Graphviz `dot`, GNU Make; for `asp prove`: SymbiYosys (`sby` v0.70, installed from source with `make install PREFIX=<env>`, its first line pointing at the env's Python), `z3-solver` 5.4 and `click` from pip; for AXI benches: `cocotbext-axi` 0.1.28 from pip; cocotb 2.x requires Verilator ≥ 5.036 (do not let older Verilator installs precede `asparse-hw` on `PATH`). The recipe is in [INSTALL.md](INSTALL.md) |
| S11 SystemVerilog formatter | `tools.verible_format`, in conda env `asparse-hw` | Verible ≥ `v0.0-3667` (commit `2024-06-10`; older builds format differently and are skipped by `asp lint`); from conda-forge as `verible=0.0_3667_g88d12889` (Apache-2.0), giving `verible-verilog-format`, `-lint` and `-syntax` in the env's `bin/`. To add it to an existing env without changing anything else: `CONDA_AGGRESSIVE_UPDATE_PACKAGES="" conda install -p <conda>/envs/asparse-hw -c conda-forge --override-channels --freeze-installed verible=0.0_3667_g88d12889` |
| FPGA synth & route (`synth_fpga`, `route_fpga`) | Vivado and Vitis HLS 2023.2 under `/opt/xilinx` | the release matching the card's XRT; a licence for the U280's part |
| U280 card (`fpga`) | XRT under `/opt/xilinx/xrt` (2.16), shell `xilinx_u280_gen3x16_xdma_1_202211_1` | serialize card runs with the card lock (see [getting-started.md](getting-started.md)); do not upgrade XRT under a card in use |
| ASAP7 7 nm (`synth_asic`, `route_asic`) | `openroad` + `sta`, a separate `yosys_asic`, `orfs_root`, `fakeram_root` | tool prefixes wired via `site.json` (`tools.*`), separate from `asparse-hw`. ABC mapping on a 70k-LUT-class netlist takes ~15–35 min |
| Model accuracy (`eval`) | conda env `tmi` (`tools.tmi` / `$ASP_TMI`) | PyTorch CUDA + `transformers` + `lm-eval` on one CUDA GPU; gated Llama 3.x models require a one-time `hf auth login` |

Other host facts that bite:

- **Disk space.** Builds, captures and links are large (a link's kept `_x` is about
  250 MB). Put `build_root` or `ASP_BUILD_DIR` on a large data disk rather than the root
  disk, and clean temporary `build/` and `sim_build/` trees after runs.
- **Editable installs in clones or worktrees.** When `agentsparse` (or
  `torch-model-injector`) is editable-installed from one checkout, running `asp` inside a
  second clone or git worktree still imports the installed checkout unless you prefix
  `PYTHONPATH=/path/to/clone/agentsparse:/path/to/clone/torch-model-injector` and pass
  `--template /path/to/clone/agentsparse-hw-template` to `asp new`.
- **Vitis HLS `-cflags` strips quotes:** pass paths as unquoted defines and stringify in C.
