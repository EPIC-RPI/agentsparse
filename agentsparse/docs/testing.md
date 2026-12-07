# Testing: tiers, slots and the merge gate

The suite has four **test tiers**, from seconds on a hosted runner to hours with vendor
tools and the card. One script runs any of them, sharded by file:

```
python scripts/run_tests.py --tier ci        # hosted CI; also the edit loop
python scripts/run_tests.py --tier merge     # before every merge
python scripts/run_tests.py --tier nightly   # before a push, on a quiet machine
python scripts/run_tests.py --tier card      # by hand, with the card free
```

(These are test tiers, unrelated to the evidence tiers of records. The runner also
accepts the older names `t0` to `t3`.)

Do not write your own `for f in tests/test_*.py` loop, `timeout` wrapper or `-k` shard:
the script already gives each file its own process, temporary directory, bounds and log,
and deletes the build trees of passing files.

## The tiers

| Tier | When | Selection (`-m`) | Host slots | Per test / per unit | Default `-j` | Measured wall |
|---|---|---|---|---|---:|---|
| `ci` | every push and pull request (GitHub Actions); while editing | `not sim and not slow_sim and not eda and not vendor and not card and not gpu and not hardware` | forbidden | 60 s / 600 s | 4 | about 2 min (3,368 tests in 237 files; 135 s at `-j 4` on 8 cores) |
| `merge` | before a branch merges into the development branch | `not slow_sim and not vendor and not card and not gpu`, then the `ci` selection again with the tools hidden (phase `ci`), and once more on the hosted runner's Python (phase `hosted`) | forbidden | 300 s / 1200 s | 4 | about 30 min |
| `nightly` | before a push of the development branch, on a quiet machine | `not card and not gpu` (vendor tests at most 3 at once) | real, wait at most 120 s | 1800 s / 3600 s | 6 | not re-measured (871 s when the suite had 1,296 tests) |
| `card` | by hand, when card or GPU code changed | `card or gpu` | real; the card lock | 1800 s / 3600 s | 1 | (not measured) |

Measured walls: the `ci` figure on eight cores of the authors' workstation (a fresh clone
measured 120 to 135 s); the `merge` figure is the order of magnitude its builders plan
for, under load from other jobs. The nightly figure excludes the ORFS route tests
(`--asic-route`).

The `ci` tier also hides the tools, as on a hosted runner: an empty site file
(`AGENTSPARSE_SITE`) and a `PATH` without the directories holding Verilator, yosys,
cocotb, Vivado, OpenROAD and the rest.

The `merge` tier has a second phase, `ci`: the `ci` tier's selection run again with the
tools hidden, so a branch whose `ci` tier would fail does not pass the merge gate (without
it, tests that started Verilator or read a site key with no marker passed every merge gate
and failed the `ci` tier). It costs about the `ci` tier's own time and the summary prints
each phase's result. That phase also hides the torch-model-injector
(`ASP_TEST_HIDE_INJECTOR=1`) and the Python packages the local environment has and
the runner does not (`ASP_TEST_HIDE_MODULES`: cocotb, z3 and the rest, listed in
`RUNNER_ABSENT` of `scripts/run_tests.py`), in its test processes; a test that passes there
passes on GitHub's runner as far as tools and packages go. Hidden means unimportable in the
test process: an `asp` or `python` subprocess a test starts still finds them. In the
`merge` phase a worktree with no injector checkout beside it needs `ASP_INJECTOR`, or the
injector's tests skip (below).

### The hosted runner's Python (phase `hosted`)

The `ci` phase still runs on the local Python (3.12) as the local login. Two failures once
reached the hosted run only: a test that pinned a float sum to the last bit (3.12's `sum`
of floats is compensated, 3.11's is not) and a hygiene test that took the service login
`runner` for a person's name. So the `merge` tier has a third phase, `hosted`: the `ci` selection once more, in an environment shaped like GitHub's runner
(`.github/workflows/ci.yml`):

- the workflow's Python (`HOSTED_PYTHON` in `scripts/run_tests.py`, 3.11) with only what
  the workflow installs (`HOSTED_PIP`: `numpy>=2`, `pytest` and `ruff` pinned, and the
  package `--no-deps`); this tree first on `PYTHONPATH`;
- an environment built afresh, not inherited: `PATH` is the interpreter's directory and
  `/usr/local/bin:/usr/bin:/bin` (without any EDA tool), `USER=LOGNAME=runner`, an empty
  `HOME` (in the log directory), `CI=true`, `GITHUB_ACTIONS=true`, the empty site file; no
  conda, `ASP_*`, `XILINX_*` or injector variable; the injector and the runner-absent
  packages hidden as in the `ci` phase.

The interpreter is `$ASP_CI_PYTHON` or the site key `ci_python`: a Python executable or a
venv directory. Before the phase runs, the interpreter is probed: its version, each pin of
`HOSTED_PIP`, the package installed, and an `agentsparse` that resolves to this tree.

- When **none is configured**, the phase is **NOT RUN**: it has its own line (`phase hosted
  (...): NOT RUN: <why>`), the tier's result line ends with `; phase hosted NOT RUN (see its
  line above)`, and `summary.json` names it at its top (`"not_run": {"hosted": "<why>"}`,
  beside `"ok"`). NOT RUN is not a failure, but a branch that merges with it has not been
  checked on the runner's Python.
- When one **is configured but is not the runner's** (another Python, a pin it lacks or does
  not meet, the package not installed or not this tree's, a path that is no interpreter), the
  phase **FAILS** before running anything: `phase hosted (...): FAILED: <why>`, the tier
  fails (`"ok": false`, `"phases_failed"` in `summary.json`) and exits 1. A stale venv
  therefore stops the gate instead of leaving it green.

Prepare the venv once per host (it is not a conda environment, and nothing else is
installed into one):

```
<a python3.11> -m venv /path/to/venv311
/path/to/venv311/bin/python -m pip install "numpy>=2" pytest==9.1.1 ruff==0.16.5
git -C <an agentsparse checkout> archive HEAD | tar -x -C /tmp/asp-src   # any commit
/path/to/venv311/bin/python -m pip install --no-deps /tmp/asp-src
```

and add `"ci_python": "/path/to/venv311"` to the site file. The installed copy of the
package only stands for the workflow's `pip install -e . --no-deps` (its metadata and the
`asp` script): every run imports the tree under test, which the probe checks. It is a copy,
not an editable install, on purpose: an editable install's finder answers for any
`agentsparse.*` module the tree under test lacks from the tree it was installed from (this
phase once found `tests/test_fresh_clone.py` copying the tree without
`agentsparse/results/` and passing only through that finder). When the
workflow's pins change, `tests/test_test_tiers.py` fails until `HOSTED_PIP` follows, and the
phase fails until the venv is re-prepared with the new pins. Known limit: the installed copy
is stale by design (it is not refreshed per run); the tree under test wins through
`PYTHONPATH`, so a test subprocess that rebuilds its environment without `PYTHONPATH` would
import that copy instead, and the probe cannot see it.

The `nightly` tier sets `AGENTSPARSE_RUN_VIVADO=1` and `AGENTSPARSE_RUN_ASAP7=1` for its
vendor tests (the real Vivado and ASAP7 runs, a minute or two each);
`--asic-route` adds `ASP_ASIC_FLOW=1` (ORFS place and route, several minutes per test).

Raw `pytest` equivalents, for one file or when the script is not at hand:

```
pytest -q -m "not sim and not slow_sim and not eda and not vendor and not card and not gpu and not hardware"
pytest -q -m "not slow_sim and not vendor and not card and not gpu"
ASP_SLOT_WAIT_S=120 AGENTSPARSE_RUN_VIVADO=1 AGENTSPARSE_RUN_ASAP7=1 pytest -q -m "not card and not gpu"
pytest -q -m "card or gpu"
```

Plain `pytest -q` runs everything except what the gates skip, and still forbids host
slots to every test not marked `vendor` (below).

## Markers, assigned centrally

| Marker | Means | Tier from |
|---|---|---|
| `sim` | an RTL simulation smoke (Verilator + cocotb), about a minute at most | merge |
| `slow_sim` | simulation sweeps: every module, width, configuration or traffic pattern | nightly |
| `eda` | open EDA tools: yosys, Verilator lint, Verible; seconds | merge |
| `vendor` | Vivado, Vitis HLS, v++, OpenROAD/ORFS, FakeRAM2.0, ASAP7 STA | nightly |
| `card` | the FPGA card and XRT, under `.card.lock` | card |
| `gpu` | a CUDA GPU | card |
| `hardware` | legacy marker from before the tiers | treated as `slow_sim` |

Unmarked tests are the `ci` tier: pure Python, no tool, no slot.

`tests/conftest.py` assigns the markers, so test files rarely carry a decorator:

1. A `skipif` gate whose reason names a tool gives that tool's class: a vendor or ASIC
   tool (Vivado, xsim, ORFS, OpenROAD, FakeRAM, ASAP7, `ASP_ASIC_FLOW`,
   `AGENTSPARSE_RUN_*`) -> `vendor`; "simulator" or "cocotb" -> `sim`; yosys, Verilator
   or Verible -> `eda`. A new test written with the file's existing gate (`needs_sim`,
   `needs_yosys`, ...) is therefore tiered with no further edit.
2. `EXPLICIT` lists tests whose tool use is gated inside the body (`pytest.skip(...)`)
   or whose gate names the wrong class.
3. `SIM_SMOKES` lists, per simulation-sweep file, the few tests that stay `sim` in the
   merge tier (one narrow and one end-to-end or planted-failure run); every other `sim`
   test of that file is `slow_sim`.
4. A test with only the legacy `hardware` marker becomes `slow_sim`.

A decorator on the test (`@pytest.mark.sim` and so on) wins over all of these; use one
only where a file mixes tiers in a way the gates cannot say. `--strict-markers` is on.

When you add a test that runs a tool: gate it on the tool with a reason naming the tool
(it then skips cleanly where the tool is absent, and lands in the right tier where it is
present). When you add a slow simulation test to a sweep file, it is `slow_sim` unless you
add it to `SIM_SMOKES`. `tests/test_test_tiers.py` fails when a name in the map no longer
exists.

The tool audit checks the assignment: with `ASP_TEST_TOOL_AUDIT` set (the script sets
it), the conftest records every EDA or vendor tool a test starts in-process, and the
summary lists tests that started one without a marker of its class. It sees tools started
from the test's own process only, not those started by an `asp` subprocess.

## Slots: forbid, fail fast, never sleep silently

Vendor and ASIC jobs take a host-wide slot (`agentsparse/hwtools/slots.py`; `vendor`
pool for Vivado, Vitis HLS and v++, `asic` pool for OpenROAD and ASAP7 STA). Before the
tiers, a waiting job printed one line (captured and hidden by `pytest -q`) and polled
forever: a mocked unit test that reached a real slot sat behind another agent's
multi-hour build with no child process (the 43-minute `test_replay_params.py` file and the
88-minute `-m "not hardware"` run).

| Variable | Values | Effect |
|---|---|---|
| `ASP_SLOT_POLICY` | `wait` (default), `failfast`, `forbid` | `forbid`: `SlotForbiddenError` at once, even with the limit off; `failfast`: `SlotBusyError` at once when every slot is held |
| `ASP_SLOT_WAIT_S` | seconds | bound on a `wait`; past it `SlotBusyError` names every holder (`pid 1234 vivado since 19:19:12`) |
| `ASP_SLOTS_DIR` | directory | slot files here instead of the site's `job_slots_dir` or `~/.cache/asp-vendor-jobs/slots` |
| `ASP_VENDOR_JOBS`, `ASP_ASIC_JOBS` | count | this process's share of the host's slots (the host's size is the site's `vendor_jobs` / `asic_jobs`); **`0` means no limit, not forbidden** |

A waiting job also repeats its message, with the holders, every 60 s.

In the suite, every test not marked `vendor` runs with `ASP_SLOT_POLICY=forbid` (the
conftest sets it per test, whatever the runner). Tests of the slot machinery and of the
wrappers driven by stand-in tools (`test_vendor_slots.py`, `test_vivado.py`,
`test_hls.py`, `test_hierarchy_cost.py`) get a private slot directory and a 60 s bound
instead; any other test can ask for the same with the `isolated_slots` fixture. `vendor`
tests wait for the real slots, at most `ASP_SLOT_WAIT_S` (120 s unless set).

Never set `ASP_VENDOR_JOBS=0 ASP_ASIC_JOBS=0` to make tests fast: it removes the host
limit, so any real vendor test that is selected runs unthrottled beside the other agents'
builds.

## The runner

`scripts/run_tests.py` (standard library only):

- collects the tier's selection once, then runs one `pytest` process per file, longest
  first from a shared queue (estimates from the tests' markers, or per test from
  `--history <summary.json>` of an earlier run); files estimated above the tier's chunk
  size (240 s, nightly 300 s) are split into chunks of test ids;
- gives each process its own session and its own `TMPDIR` and `--basetemp` (one directory
  in the system temporary directory, not under the home directory: headless Chrome has
  dumped core with `TMPDIR` there), deletes it when the file passes and keeps it
  (named in the summary) when the file fails. The test studies build inside it, an
  exported `ASP_BUILD_DIR` cleared, except in the vendor tier, whose large builds
  follow `ASP_BUILD_DIR` when it is set (to keep them off a small root disk; a `TMPDIR` on
  a larger disk moves the rest);
- bounds each test (`ASP_TEST_TIMEOUT_S`, enforced by the conftest with a stack dump) and
  each process (the whole process group is killed), and starts no unit after the tier's
  wall bound;
- writes `summary.json` and `summary.md` (per unit: selected, passed, failed, errors,
  skipped, seconds, status; failing test ids; the tool audit) to `--log-dir`, or prints
  them and removes a temporary directory.

Useful options: `-j N`, `--files tests/test_x.py ...` (or test ids), `--touched` (test
files that this branch or the working tree changed, or that name a changed module or
harness; everything when `tests/conftest.py` or `pyproject.toml` changed), `--plan` (print
the units and stop), `--slot-wait S`, `--asic-route`, `--keep-tmp`, `--pytest-arg ARG`.

## The merge gate

**Builder, while working:** `--tier ci` after edits (seconds), `--tier merge --touched` on
what you changed.

**Builder, before hand-back** (report both summary lines verbatim):

1. `ruff check .`
2. `python scripts/run_tests.py --tier merge -j 4` -> `tier merge: OK: ...`

and, when the package changes:

- RTL, testbenches, simulation harnesses or verification flows (`agentsparse/harness/*/rtl`
  and `tb`, `flow/rtl.py`, `verify/`): also `--tier nightly --files <the simulation test
  files of that harness>`. Simulation takes no host slot, so this runs on a busy machine.
- vendor wrappers (`hwtools/vivado.py`, `hwtools/launch.py`, `asic/`): also
  `--tier nightly --files <their test files>`. If it fails with `SlotBusyError` because
  other builds hold every slot, quote the holder line so those files can be re-run once a
  slot opens before merging.

**Maintainer merge gate:** merge a branch into the development branch only with a green
merge-tier line for the branch as merged (re-run `--tier merge` after a conflicting merge). Before
pushing the development branch, or tagging, run `--tier nightly -j 6 --log-dir <dir>` on a quiet machine
and keep its `summary.md`. A package touching `runtime/card.py`, `harness/*/fpga/` or a
card backend also needs `--tier card` (with the card free and its lock taken).

## Style rule changes

A change to a lint rule that makes it reject more (a new rule, a tightening) is recorded
in `agentsparse/lint/rules.py` (`VERSIONS`) under the style contract's version. The
rule for now is fix-forward, with the opt-in mode (a newer rule's findings
shown as "not done" until the study opts in) built before a rule change stops an existing
study. Until it is built (`rules.OPT_IN_BUILT`), `tests/test_lint_rule_versions.py` lists
every change of the current version with the findings it adds to the shipped RTL and the
open studies (`CHANGES_ADD_FINDINGS`), and fails when a change is missing from the list or
adds any. Fill it from `asp lint` before and after the change on each of them.

## Mutation check

`python scripts/mutation_check.py [--only ID ...]` plants a fixed, reviewed list of
realistic faults (file, original text, mutated text, the tests expected to catch it) one at
a time in a scratch copy of the tree and runs those tests with the merge tier's selection
and per-test bound. Verdicts, from the run's junit file: KILLED (a test failed on
behaviour; the test is named), SURVIVED, BUILD (the only failure is a simulation that did
not build, a Verilator warning: not a behavioural kill), ERROR, TIMEOUT (the run's process
group is killed), NOT RUN (all skipped), STALE (the original text is gone), BROKEN (the
tests fail unmutated). The list is `scripts/mutants.py`; an entry with a `known` reason
(a fault accepted as surviving for now) reads KNOWN and is listed apart. Exit 0 only when
every other mutant is killed. It is not part of a tier (about 20 minutes); run it after
changing tests or tiering. When code moves, update the entry.

`--touched` selects test files by the changed paths (staged, unstaged, untracked and the
branch's commits): a changed module or package file's stem and its subpackage (a harness:
its name), the file name of any changed file that is not Python (`schema.json`, `*.cpp`,
`*_props.sv`, `docs/*.md`), the top directory of changed test data or fixtures
(`tests/fixtures/lint/...` -> tests naming `lint`), the documentation tests for any changed
`.md`; everything for `tests/conftest.py`, `pyproject.toml` or `agentsparse/__init__.py`.
It exits 1 when files changed but no test names any of them.

## A fresh clone

The suite passes in a clone with nothing around it: no workspace `.card.lock` above it, no
injector or template checkout beside it, no site file, an empty home directory. Nothing
may depend on those: a test that needs a card lock passes its own file, a test that needs
a site key or a sibling checkout skips naming it. `tests/test_fresh_clone.py` copies the
tree to a temporary directory and runs a file of each past cause there.

```
git clone <url> && cd <repository>/agentsparse
python -m venv .venv && . .venv/bin/activate     # or an existing environment
pip install "numpy>=2" pytest==9.1.1 ruff==0.16.5
pip install -e . --no-deps
ruff check .
python scripts/run_tests.py --tier ci -j 4       # what CI runs; about two minutes
ASP_INJECTOR=<torch-model-injector checkout> python scripts/run_tests.py --tier merge -j 4
```

The first two `run_tests.py` lines need no tool and no other repository. The `merge` tier
also needs Verilator, cocotb, yosys and Verible (in `PATH` or the site file) for its own
phase, and runs its `ci` phase as without the injector and those packages whatever is
installed.

What skips, and why (each skip names its reason; files skipped whole at collection are
listed by the runner as `SKIPPED FILE phase:file: reason`):

| Missing | What skips |
|---|---|
| the torch-model-injector (`ASP_INJECTOR`, an install, or `../torch-model-injector`) | 11 files whole at collection (`INJECTOR_FILES` in `tests/conftest.py`: the bridge and replay tests) and 14 tests that ask for `needs_injector` (spec parsing); `asp regress` itself needs it only for a replay |
| cocotb | `test_harness_sim_checks.py` and `test_operator_writeport_bench.py` at collection; the `ci`-tier tests that import it (`test_operator_memory_plan`'s `tb.common` test, `test_operator_fastsim::test_the_cocotb_memory_reads_the_slots_beat`, `test_operator_study::test_unit_env_traffic_metrics`); and every simulation test (`sim`, not in the `ci` tier) |
| a template checkout (site `template`, or `../agentsparse-hw-template`) | the `asp new` tests (about 23) |
| `tclsh` | the Tcl-generation tests (about 18) |
| torch | 2 tests, and with the injector a third (an injector module that imports torch) |
| sibling case studies, ORFS/ASAP7, SymbiYosys, AutoBridge | one test each |
| a sibling injector checkout (even with `ASP_INJECTOR`) | `test_found_without_torch_or_an_install`, which tests the sibling lookup itself |

**The tree names no machine** (`tests/test_package_hygiene.py`): every tracked file,
binary files and zip members included, holds no absolute path into a home, data, scratch,
mount or root user's directory (the roots are listed in the test's `HOST_DIR`), no login
name in any case, and no host name of the machine the tests run
on or of its DNS domain; made-up paths a test or a doc example is about are allowed by
file and exact string, each with its reason. A site's other machines are named to the test
as regular expressions, from the host only, so the public tree names none of them:
`ASP_HYGIENE_HOSTS` (comma-separated) or the site file's `hygiene_hosts` (a list).

## What hosted CI claims

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request, and when
started by hand: `ruff check .` and the `ci` tier on Python 3.11 without simulators, EDA or
vendor tools. It tries to install the torch-model-injector's torch-free part and goes on
when that fails; the injector's tests then skip, as above. It covers the record and contract schemas,
staleness and retraction rules, golden models, the static style and header grammar,
dossiers, `asp next` guidance and command orchestration with mocked tools. It does **not**
claim RTL simulation, synthesis, timing closure, ASIC layout, FPGA bitstreams, or any card
or GPU run. Those claims come from the `merge` tier (Verilator, cocotb, yosys, Verible),
the `nightly` tier (simulation sweeps, Vivado, Vitis HLS, OpenROAD/ASAP7) and the
`card` tier, all run locally on a host with those tools.

## Pitfalls

- The per-test bound covers the test body (the `call` phase), not module-scoped fixture
  setup; the per-unit bound covers everything.
- A test marked `load_scaled(cap_s=...)` runs one CPU-bound tool (a formal proof): when
  its bound expires on a host whose five-minute load is above its CPU count, the bound
  grows by load / CPUs, never past `cap_s` (the tool's own bound). On an idle host it is
  the tier's bound as before (such a proof ran past the merge tier's 300 s on a host loaded
  by several agents, and passed alone). A few tests are still load-sensitive without that
  marker; re-run a timed-out test alone before reading it as a failure.
- A tool started in its own session by the code under test (for example a watched
  simulation) is outside the runner's process group; the per-test bound still stops the
  test, and the tool's own timeout stops the tool.
- Splitting a long file into chunks rebuilds what a module-scoped fixture would have
  shared; the nightly chunk size trades that against wall time.
- `pytest` exit code 5 (nothing selected in that file) counts as success.
