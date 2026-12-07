#!/usr/bin/env python3
"""Run one test tier of this repository, sharded by file, with the tier's markers, slot
policy and timeouts (docs/testing.md). Standard library only.

    python scripts/run_tests.py --tier ci                # hosted CI: no EDA tools, seconds
    python scripts/run_tests.py --tier merge -j 4        # before every merge into next
    python scripts/run_tests.py --tier nightly -j 6      # all of it but the card and GPU
    python scripts/run_tests.py --tier card              # by hand, with the card free
    python scripts/run_tests.py --tier merge --touched   # files this branch touched
    python scripts/run_tests.py --tier nightly --files tests/test_stream_sim.py

Each unit (a test file, or a chunk of a long one) runs as its own ``pytest`` process in
its own session: its own ``TMPDIR`` and ``--basetemp`` in the system temporary directory
(removed when the unit passes), a per-test bound (``ASP_TEST_TIMEOUT_S``, enforced in
tests/conftest.py) and a per-unit bound after which the whole process group is killed.
Units are started longest first (LPT) from a shared queue, so the long simulation files
begin at once on separate workers. The nightly tier runs its vendor-tool tests in the
same pool but never more of them at once than ``--vendor-jobs``, with real host slots and
a bounded slot wait (``ASP_SLOT_WAIT_S``); every other tier forbids host slots
(``ASP_SLOT_POLICY=forbid``). The ``ci`` tier also hides the EDA tools: an empty site
file and a ``PATH`` without the directories that hold them, as on a hosted runner. The
``merge`` tier runs the ``ci`` selection a second time that way (its phase ``ci``), and
with the torch-model-injector and the Python packages a hosted runner lacks hidden too
(``ASP_TEST_HIDE_INJECTOR``, ``ASP_TEST_HIDE_MODULES``, tests/conftest.py), so a branch
whose ci tier would fail on a hosted runner or a fresh clone does not pass the merge gate.
``--hide-injector`` hides the injector in any tier. Its third phase, ``hosted``, runs the
same selection once more in an environment shaped like the hosted runner
(.github/workflows/ci.yml): the workflow's Python (a prepared venv named by
``$ASP_CI_PYTHON`` or the site key ``ci_python``) with only what the workflow installs, a
service login (``USER=LOGNAME=runner``), an empty ``HOME``, ``CI=true``, no tool and no
injector. With no such interpreter configured the phase is NOT RUN, said on its own line,
on the tier's result line and in ``summary.json`` (``not_run``); that is not a failure. A
configured interpreter that is not the runner's FAILS the phase and the tier.

Output: a table per unit, the slowest units, every failing test id and, with ``--log-dir``,
``summary.json`` and ``summary.md`` there (otherwise a temporary directory, removed at
exit). The tool audit (``ASP_TEST_TOOL_AUDIT``) lists tests that started an EDA or vendor
tool in-process without the marker of its cost class.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"

# tests/conftest.py makes the torch-model-injector unimportable under this (the merge
# tier's ci phase, --hide-injector): a fresh clone or a hosted runner may not have it.
HIDE_INJECTOR_ENV = "ASP_TEST_HIDE_INJECTOR"
SKIPS_ENV = "ASP_TEST_COLLECT_SKIPS"  # tests/conftest.py: files skipped at collection
HIDE_MODULES_ENV = "ASP_TEST_HIDE_MODULES"  # tests/conftest.py: modules made unimportable
# Python packages the workstation environment (asparse-hw) has and the hosted runner does
# not (.github/workflows/ci.yml installs numpy, pytest and ruff only): the merge tier's ci
# phase hides them in its test processes (2026-11-26: two test files imported cocotb at
# the top and failed collection on a runner while every merge gate passed).
RUNNER_ABSENT = ("cocotb", "cocotb_bus", "cocotbext", "find_libpython", "scapy", "z3",
                 "click", "torch")

# The hosted runner (.github/workflows/ci.yml): its Python and what it pip-installs besides
# the package (``pip install -e . --no-deps``). tests/test_test_tiers.py fails when the
# workflow and these disagree; the merge tier's hosted phase checks its interpreter against
# them before it runs.
HOSTED_PYTHON = "3.11"
HOSTED_PIP = ("numpy>=2", "pytest==9.1.1", "ruff==0.16.5")
CI_PYTHON_ENV = "ASP_CI_PYTHON"  # the hosted phase's interpreter, or a venv directory
CI_PYTHON_KEY = "ci_python"  # the same, as a key of the site file
# What the hosted phase's processes see besides PATH, PYTHONPATH, HOME and the hidden site:
# a service account's login (2026-11-26: a hygiene test took the login ``runner`` for a
# person's name; the workstation's login never showed it) and the variables GitHub sets.
HOSTED_ENV = (("USER", "runner"), ("LOGNAME", "runner"), ("CI", "true"),
              ("GITHUB_ACTIONS", "true"), ("LANG", "C.UTF-8"))
HOSTED_SYSTEM_PATH = ("/usr/local/bin", "/usr/bin", "/bin")

# Tool binaries whose directories the ci tier drops from PATH.
TOOL_BINARIES = ("verilator", "yosys", "cocotb-config", "iverilog", "vivado", "vitis_hls",
                 "v++", "openroad", "sta", "xbutil", "verible-verilog-syntax",
                 "verible-verilog-format", "verible-verilog-lint")


@dataclass(frozen=True)
class Phase:
    """One marker selection of a tier and how its tests run."""

    name: str
    expr: str
    slot_policy: str  # ASP_SLOT_POLICY for the unit processes
    max_parallel: int | None = None  # cap on concurrent units of this phase
    env: tuple[tuple[str, str], ...] = ()
    hide_tools: bool = False  # an empty site file and no EDA tool on PATH (the ci tier's)
    hide_injector: bool = False  # the torch-model-injector made unimportable (conftest)
    hide_modules: tuple[str, ...] = ()  # these Python packages made unimportable (conftest)
    # run by the hosted runner's interpreter, in its environment (hosted_env); NOT RUN when
    # none is configured (hosted_python)
    hosted: bool = False


@dataclass(frozen=True)
class Tier:
    name: str
    purpose: str
    phases: tuple[Phase, ...]
    jobs: int  # default -j
    test_timeout_s: float  # per test
    unit_timeout_s: float  # per pytest process
    wall_s: float  # no unit starts after this
    hide_tools: bool = False
    chunk_s: float = 240.0  # files estimated above this are split into chunks

    @property
    def expr(self) -> str:
        return self.phases[0].expr if len(self.phases) == 1 else \
            " or ".join(f"({p.expr})" for p in self.phases)

    @property
    def slot_policy(self) -> str:
        return self.phases[0].slot_policy


CI_EXPR = ("not sim and not slow_sim and not eda and not vendor and not card and not gpu "
           "and not hardware")
TIERS: dict[str, Tier] = {
    "ci": Tier("ci", "hosted CI: pure Python, no EDA tool, no host slot",
               (Phase("ci", CI_EXPR, "forbid"),),
               jobs=4, test_timeout_s=60, unit_timeout_s=600, wall_s=600, hide_tools=True),
    # the second phase is the ci tier itself, tools hidden: a test that passes in merge
    # but needs a tool or a site key it carries no marker for fails the gate here, not
    # on the hosted runner (2026-11-25: the ci tier failed 36 tests on next unnoticed)
    "merge": Tier("merge", "before every merge into next: ci + simulation smokes + open EDA, "
                  "and the ci selection again with the tools and the injector hidden, and on "
                  "the hosted runner's Python as its login",
                  (Phase("merge", "not slow_sim and not vendor and not card and not gpu",
                         "forbid"),
                   Phase("ci", CI_EXPR, "forbid", hide_tools=True, hide_injector=True,
                         hide_modules=RUNNER_ABSENT),
                   # and once more on the runner's Python, as the runner's login (2026-11-26:
                   # a float sum pinned to the last bit, compensated in 3.12 and not in 3.11,
                   # and the login `runner` read as a person's name failed only there)
                   Phase("hosted", CI_EXPR, "forbid", hide_tools=True, hide_injector=True,
                         hide_modules=RUNNER_ABSENT, hosted=True)),
                  jobs=4, test_timeout_s=300, unit_timeout_s=1200, wall_s=1800),
    "nightly": Tier("nightly", "all but the card and the GPU: sweeps and vendor tools",
                    (Phase("sim", "not vendor and not card and not gpu", "forbid"),
                     Phase("vendor", "vendor and not card and not gpu", "wait",
                           max_parallel=3,
                           env=(("AGENTSPARSE_RUN_VIVADO", "1"),
                                ("AGENTSPARSE_RUN_ASAP7", "1")))),
                    jobs=6, test_timeout_s=1800, unit_timeout_s=3600, wall_s=3 * 3600,
                    chunk_s=300.0),
    "card": Tier("card", "by hand: the FPGA card (under its lock) and the GPU",
                 (Phase("card", "card or gpu", "wait", max_parallel=1),),
                 jobs=1, test_timeout_s=1800, unit_timeout_s=3600, wall_s=4 * 3600),
}
ALIASES = {"t0": "ci", "t1": "merge", "t2": "nightly", "t3": "card"}  # design 09's names

# Estimated seconds per test by its heaviest marker, for the longest-first order when no
# --history is given: mean junit seconds per test of each class in the recorded nightly
# run of 2026-11-20 (load average about 49 on 64 cores), rounded.
CLASS_S: dict[str, float] = {"vendor": 30.0, "slow_sim": 27.0, "sim": 31.0, "eda": 1.5,
                             "card": 60.0, "gpu": 60.0, "": 0.1}
CLASS_ORDER = ("vendor", "card", "gpu", "slow_sim", "sim", "eda")


def estimate(marks: list[str]) -> float:
    for c in CLASS_ORDER:
        if c in marks:
            return CLASS_S[c]
    return CLASS_S[""]


def resolve_tier(name: str) -> str:
    name = ALIASES.get(name.lower(), name.lower())
    if name not in TIERS:
        raise SystemExit(f"no tier {name!r}; tiers: {', '.join(TIERS)}")
    return name


@dataclass
class Unit:
    name: str
    args: list[str]
    hint: float
    phase: Phase | None = None
    items: int = 0
    result: dict = field(default_factory=dict)


def lpt_order(units: list[Unit]) -> list[Unit]:
    return sorted(units, key=lambda u: (-u.hint, u.name))


def lpt_loads(units: list[Unit], workers: int) -> list[float]:
    """Per-worker estimated load when ``units`` are started longest first."""
    loads = [0.0] * max(1, workers)
    for u in lpt_order(units):
        loads[loads.index(min(loads))] += u.hint
    return loads


def split_units(fname: str, ids: list[str], hint: float, chunk_s: float) -> list[Unit]:
    """One unit for the file, or (estimated above ``chunk_s``) chunks of its test ids."""
    k = min(len(ids), math.ceil(hint / chunk_s)) if hint > chunk_s else 1
    if k <= 1:
        return [Unit(fname, [f"tests/{fname}"], hint, items=len(ids))]
    chunks = [ids[i::k] for i in range(k)]
    return [Unit(f"{fname}#{i + 1}of{k}", c, hint / k, items=len(c))
            for i, c in enumerate(chunks)]


def sanitized_path(path: str) -> str:
    """``path`` without the directories that hold an EDA or vendor tool."""
    keep = []
    for d in path.split(os.pathsep):
        if d and not any(os.path.exists(os.path.join(d, t)) for t in TOOL_BINARIES):
            keep.append(d)
    return os.pathsep.join(keep)


def git_lines(*args: str) -> list[str]:
    proc = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def changed_files(base: str, root: Path = ROOT) -> set[str]:
    """Paths this branch changed against ``base``, and the working tree's changes: staged,
    unstaged and untracked (not ignored) files, from ``git status --porcelain -z`` read
    unstripped (its records start with two status columns, the first often a blank)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True).stdout

    changed = {ln.strip() for ln in git("diff", "--name-only", f"{base}...HEAD").splitlines()
               if ln.strip()}
    records = git("status", "--porcelain", "-z", "--untracked-files=all").split("\0")
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if len(rec) < 4:
            continue
        changed.add(rec[3:])
        if rec[0] in "RC" or rec[1] in "RC":
            i += 1  # a rename or copy: the source path follows as its own record
    return changed


# A change to one of these can break any test: --touched selects every test file.
RUN_ALL = frozenset({"tests/conftest.py", "pyproject.toml", "agentsparse/__init__.py"})
# The tests that read the documentation directory as a whole (a changed page is checked
# by them even when no test names it): they build a path to ``docs``.
DOC_TESTS = re.compile(r"""["']docs["']""")


def touch_keys(changed: set[str]) -> tuple[set[str], set[str]]:
    """(words, file names) that select the test files to run for ``changed``: the stem of
    a changed module or package file and its subpackage (a harness: the harness's name);
    the name of any changed file that is not Python (``schema.json``, ``tapa_example.cpp``,
    ``asp_fifo_props.sv``, ``export.md``); the top directory of a changed test data or
    fixture file (``tests/fixtures/lint/bad_S1/x.sv`` -> ``lint``)."""
    words: set[str] = set()
    names: set[str] = set()
    for c in changed:
        path = Path(c)
        parts = path.parts
        if not parts or (c.startswith("tests/test_") and c.endswith(".py")):
            continue
        if path.suffix != ".py":
            names.add(path.name)
        if (path.suffix == ".py" or parts[0] == "agentsparse") and path.stem != "__init__":
            words.add(path.stem)
        if parts[0] == "agentsparse" and len(parts) > 2:
            words.add(parts[2] if parts[1] == "harness" and len(parts) > 3 else parts[1])
        elif parts[0] == "tests" and len(parts) > 3:
            words.add(parts[2])  # tests/data/xclbin/x.txt -> the tests that name xclbin
    return words, names


def touched_files(base: str, changed: set[str] | None = None) -> list[str]:
    """Test files to run for what this branch changed (against ``base``) and the working
    tree: changed test files, and test files that name a changed module, package file,
    subpackage or harness (:func:`touch_keys`); every test file when :data:`RUN_ALL`
    holds a changed path."""
    if changed is None:
        changed = changed_files(base)
    tests = sorted(TESTS.glob("test_*.py"))
    if changed & RUN_ALL:
        return [f"tests/{t.name}" for t in tests]
    out = {c for c in changed if c.startswith("tests/test_") and c.endswith(".py")
           and (ROOT / c).is_file()}
    words, names = touch_keys(changed)
    docs = any(c.endswith(".md") for c in changed)
    for t in tests:
        text = t.read_text(errors="replace")
        if any(re.search(rf"\b{re.escape(w)}\b", text) or w in t.stem for w in words) \
                or any(n in text for n in names) or (docs and DOC_TESTS.search(text)):
            out.add(f"tests/{t.name}")
    return sorted(out)


def collect(python: str, expr: str, files: list[str], env: dict[str, str],
            scratch: Path, skips: dict[str, str] | None = None
            ) -> dict[str, dict[str, list[str]]]:
    """Selected test ids per file name, each with its tier markers (tests/conftest.py
    writes them to ``ASP_TEST_COLLECT_MARKS``). Files skipped whole at collection (a file
    that needs the injector where there is none) go into ``skips``, file -> reason: they
    have no test to run, and the summary names them."""
    key = abs(hash((expr, tuple(files))))
    out_json = scratch / f"collect-{key}.json"
    skips_json = scratch / f"collect-{key}.skips.json"
    cmd = [python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
           "-m", expr, *files]
    proc = subprocess.run(cmd, cwd=ROOT, env={**env, "ASP_TEST_COLLECT_MARKS": str(out_json),
                                              SKIPS_ENV: str(skips_json)},
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    if proc.returncode not in (0, 5) or not out_json.is_file():
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise SystemExit(f"collection failed (exit {proc.returncode}): {' '.join(cmd)}")
    out: dict[str, dict[str, list[str]]] = {}
    for nodeid, marks in json.loads(out_json.read_text()).items():
        fname = nodeid.split("::")[0].split("/")[-1]
        out.setdefault(fname, {})[nodeid] = marks
    out_json.unlink()
    if skips_json.is_file():
        if skips is not None:
            skips.update({n.split("/")[-1]: why
                          for n, why in json.loads(skips_json.read_text()).items()})
        skips_json.unlink()
    return out


def parse_junit(path: Path) -> dict:
    res = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "failures": [],
           "tests": []}
    if not path.is_file():
        return res
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return res
    for case in root.iter("testcase"):
        cid = _test_id(case.get("classname", ""), case.get("name", ""))
        t = float(case.get("time") or 0.0)
        state = "passed"
        msg = ""
        for tag in ("failure", "error", "skipped"):
            el = case.find(tag)
            if el is not None:
                state = {"failure": "failed", "error": "errors", "skipped": "skipped"}[tag]
                msg = (el.get("message") or "").splitlines()[0][:300] if el.get("message") \
                    else ""
                break
        res[state] += 1
        res["tests"].append({"id": cid, "state": state, "seconds": round(t, 2)})
        if state in ("failed", "errors"):
            res["failures"].append({"id": cid, "message": msg})
    return res


def _test_id(classname: str, name: str) -> str:
    """``tests/test_x.py::[Class::]name`` from a junit classname ``tests.test_x[.Class]``."""
    parts = classname.split(".")
    for i in range(len(parts), 0, -1):
        if (ROOT / Path(*parts[:i])).with_suffix(".py").is_file():
            return "::".join(["/".join(parts[:i]) + ".py", *parts[i:], name])
    return f"{classname}::{name}"


def kill_group(proc: subprocess.Popen) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


# A unit's TMPDIR is <base>/asp-t-XXXXXXXX (15 characters after the base); it must stay
# under 40 characters (see run_unit), so a long caller TMPDIR is not used as the base.
TMPDIR_LIMIT = 40


def _short_tmp_base() -> str | None:
    """The caller's temporary directory when a unit directory under it stays short, else
    the first writable short system directory (``/tmp``, ``/var/tmp``); ``None`` (the
    caller's) when there is none."""
    base = tempfile.gettempdir()
    if len(base) + 15 < TMPDIR_LIMIT:
        return None
    for d in ("/tmp", "/var/tmp"):
        if os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK):
            return d
    return None


def _site_file(env: dict[str, str]) -> Path | None:
    """The site file ``env`` names (agentsparse/hwtools/site.py's lookup, standard library)."""
    for cand in (env.get("AGENTSPARSE_SITE"), "~/.config/agentsparse/site.json"):
        if cand and Path(cand).expanduser().is_file():
            return Path(cand).expanduser()
    return None


CONFIGURED = "configured: "  # hosted_python's why when an interpreter is named but unusable


def hosted_python(env: dict[str, str]) -> tuple[str | None, str]:
    """The hosted phase's interpreter and where it was named (``$ASP_CI_PYTHON``, else the
    site key ``ci_python``): a Python executable or a venv directory (its ``bin/python``).
    ``(None, why)`` when none is configured, or (``why`` starting with
    :data:`CONFIGURED`) when the one named is not an interpreter."""
    raw, src = env.get(CI_PYTHON_ENV, "").strip(), f"${CI_PYTHON_ENV}"
    if not raw:
        site = _site_file(env)
        try:
            raw = str(json.loads(site.read_text()).get(CI_PYTHON_KEY) or "") if site else ""
        except (OSError, ValueError):
            raw = ""
        src = f"site key {CI_PYTHON_KEY} ({site})"
    if not raw:
        return None, (f"no Python {HOSTED_PYTHON} configured (${CI_PYTHON_ENV} or the site key "
                      f"{CI_PYTHON_KEY}; docs/testing.md, \"The hosted runner's Python\")")
    exe = Path(raw).expanduser()
    if exe.is_dir():
        exe = exe / "bin" / "python"
    if not (exe.is_file() and os.access(exe, os.X_OK)):
        return None, f"{CONFIGURED}{src} names {raw}, which is not an interpreter or a venv"
    return str(exe), src


# What the hosted phase's interpreter has, read in the phase's own environment.
PROBE = """
import json, sys
from importlib import metadata
out = {"version": "%d.%d.%d" % sys.version_info[:3], "dists": {}}
for name in sys.argv[1:]:
    try:
        out["dists"][name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        out["dists"][name] = None
try:
    import agentsparse
    out["agentsparse"] = agentsparse.__file__
except Exception as exc:
    out["agentsparse"], out["agentsparse_error"] = None, repr(exc)
print(json.dumps(out))
"""


def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def hosted_problems(probe: dict) -> list[str]:
    """Where the probed interpreter is not the hosted runner's: its Python version
    (:data:`HOSTED_PYTHON`), a pin of :data:`HOSTED_PIP` it does not meet, the package not
    installed in it, or an ``agentsparse`` that is not this tree's."""
    out = []
    if not probe.get("version", "").startswith(HOSTED_PYTHON + "."):
        out.append(f"it is Python {probe.get('version', '?')}, the workflow's is {HOSTED_PYTHON}")
    for req in HOSTED_PIP:
        name, op, want = re.match(r"([A-Za-z0-9_.-]+)(==|>=)(.+)", req).groups()
        have = probe.get("dists", {}).get(name)
        if have is None:
            out.append(f"{name} is not installed ({req})")
        elif (have != want) if op == "==" else (_vtuple(have) < _vtuple(want)):
            out.append(f"it has {name} {have}, the workflow installs {req}")
    if probe.get("dists", {}).get("agentsparse") is None:
        out.append("the package is not installed in it (pip install --no-deps <a checkout>)")
    where = probe.get("agentsparse")
    if not where or not Path(where).resolve().is_relative_to(ROOT):
        why = where or probe.get("agentsparse_error")
        out.append(f"its agentsparse is not this tree's ({why})")
    return out


def probe_hosted(python: str, env: dict[str, str]) -> tuple[dict, list[str]]:
    """Run :data:`PROBE` with ``python`` in ``env``: (what it found, :func:`hosted_problems`)."""
    names = [re.match(r"[A-Za-z0-9_.-]+", r).group(0) for r in HOSTED_PIP] + ["agentsparse"]
    try:
        proc = subprocess.run([python, "-c", PROBE, *names], cwd=ROOT, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=120)
        found = json.loads(proc.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        return {}, [f"{python} could not be probed ({exc})"]
    return found, hosted_problems(found)


def hosted_env(base: dict[str, str], python: str, home: Path, site: Path) -> dict[str, str]:
    """The hosted phase's environment, built afresh rather than inherited (nothing of the
    workstation's: no conda, ``ASP_*``, ``XILINX_*`` or injector variable): the
    interpreter's directory and the system directories on ``PATH`` (no EDA tool), this tree
    on ``PYTHONPATH``, an empty ``HOME``, the empty site file, :data:`HOSTED_ENV`."""
    home.mkdir(parents=True, exist_ok=True)
    path = os.pathsep.join([str(Path(python).parent),
                            sanitized_path(os.pathsep.join(HOSTED_SYSTEM_PATH))])
    return {"PATH": path, "HOME": str(home), "AGENTSPARSE_SITE": str(site),
            "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1", **dict(HOSTED_ENV)}


def resolve_hosted(tier: Tier, env: dict[str, str], envs: dict[str, dict[str, str]],
                   log_dir: Path) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """For each hosted phase of ``tier``: its interpreter and its environment (replacing
    its entry of ``envs``); why it is NOT RUN (no interpreter configured: not a failure);
    or why it FAILED (one is configured but it is not the runner's: a failure of the phase
    and the tier, so a stale venv cannot leave every gate green).
    Returns ``(pythons, not_run, failed)``."""
    pythons: dict[str, str] = {}
    not_run: dict[str, str] = {}
    failed: dict[str, str] = {}
    for p in tier.phases:
        if not p.hosted:
            continue
        python, src = hosted_python(env)
        if python is None:
            (failed if src.startswith(CONFIGURED) else not_run)[p.name] = \
                src.removeprefix(CONFIGURED)
            continue
        e = hosted_env(env, python, log_dir / f"home-{p.name}", log_dir / "empty_site.json")
        for k in (HIDE_INJECTOR_ENV, HIDE_MODULES_ENV):
            if k in envs[p.name]:
                e[k] = envs[p.name][k]
        e["ASP_SLOT_POLICY"] = p.slot_policy
        found, problems = probe_hosted(python, e)
        if problems:
            failed[p.name] = f"{python} (from {src}) is not the hosted runner's: " + \
                "; ".join(problems) + " (re-prepare it: docs/testing.md)"
            continue
        envs[p.name] = e
        pythons[p.name] = python
    return pythons, not_run, failed


def phase_envs(tier: Tier, env: dict[str, str], log_dir: Path,
               args: argparse.Namespace) -> dict[str, dict[str, str]]:
    """The environment of each phase of ``tier``, for its collection and its units alike:
    a phase that hides the tools (or every phase of a tier that does) gets an empty site
    file and a PATH without the tool directories."""
    empty = log_dir / "empty_site.json"
    empty.write_text("{}\n")
    hidden = {"AGENTSPARSE_SITE": str(empty), "PATH": sanitized_path(env.get("PATH", ""))}
    out = {}
    for p in tier.phases:
        e = dict(env, ASP_SLOT_POLICY=p.slot_policy, **dict(p.env))
        if p.hide_tools or tier.hide_tools:
            e.update(hidden)
        if p.hide_injector or getattr(args, "hide_injector", False):
            e[HIDE_INJECTOR_ENV] = "1"
        if p.hide_modules:
            e[HIDE_MODULES_ENV] = ",".join(p.hide_modules)
        if getattr(args, "asic_route", False) and p.name == "vendor":
            e["ASP_ASIC_FLOW"] = "1"
        out[p.name] = e
    return out


class Runner:
    def __init__(self, tier: Tier, args: argparse.Namespace, log_dir: Path,
                 base_env: dict[str, str],
                 phase_envs: dict[str, dict[str, str]] | None = None,
                 pythons: dict[str, str] | None = None) -> None:
        self.tier = tier
        self.args = args
        self.log_dir = log_dir
        self.base_env = base_env
        # each unit runs in its phase's environment (2026-11-25: the merge
        # tier's ci phase hid the tools at collection only and ran with them)
        self.phase_envs = phase_envs or {}
        self.pythons = pythons or {}  # a phase's own interpreter (the hosted phase's)
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.phase_sems = {p.name: threading.Semaphore(p.max_parallel)
                           for p in tier.phases if p.max_parallel}
        self.procs: set[subprocess.Popen] = set()
        self.stop = threading.Event()

    def unit_env(self, unit: Unit, tmp: Path) -> dict[str, str]:
        env = dict(self.phase_envs.get(unit.phase.name, self.base_env))
        env.update(dict(unit.phase.env))
        env["ASP_SLOT_POLICY"] = unit.phase.slot_policy
        if unit.phase.slot_policy == "wait":
            env["ASP_SLOT_WAIT_S"] = str(self.args.slot_wait)
        if self.args.asic_route and unit.phase.name == "vendor":
            env["ASP_ASIC_FLOW"] = "1"
        env["ASP_TEST_TIMEOUT_S"] = str(self.args.test_timeout or self.tier.test_timeout_s)
        env["TMPDIR"] = str(tmp)
        if not self.args.no_audit:
            (self.log_dir / "audit").mkdir(exist_ok=True)
            env["ASP_TEST_TOOL_AUDIT"] = str(self.log_dir / "audit" / f"{_slug(unit)}.jsonl")
        return env

    def run_unit(self, unit: Unit) -> None:
        slug = _slug(unit)
        # TMPDIR and basetemp in the system temporary directory, not the log directory:
        # headless Chrome (test_hwdoc_logic) dumped core with TMPDIR under a home-directory
        # path on one workstation, and Yosys 0.68 yosys-abc hangs when len(TMPDIR) >= 40 chars.
        # Kept (and named in the summary) when the unit fails.
        tmp = Path(tempfile.mkdtemp(prefix="asp-t-", dir=_short_tmp_base()))
        junit = self.log_dir / "junit" / f"{slug}.xml"
        junit.parent.mkdir(exist_ok=True)
        log = self.log_dir / "logs" / f"{slug}.log"
        log.parent.mkdir(exist_ok=True)
        python = self.pythons.get(unit.phase.name, self.args.python)
        cmd = [python, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider",
               "-m", unit.phase.expr, f"--junitxml={junit}", f"--basetemp={tmp / 'pytest'}",
               *self.args.pytest_arg, *unit.args]
        timeout = self.args.unit_timeout or self.tier.unit_timeout_s
        t0 = time.monotonic()
        status = "ok"
        with open(log, "w") as fh:
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=self.unit_env(unit, tmp),
                                    stdin=subprocess.DEVNULL, stdout=fh,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            with self.lock:
                self.procs.add(proc)
            try:
                code = proc.wait(timeout)
            except subprocess.TimeoutExpired:
                kill_group(proc)
                code = None
                status = f"killed after {timeout:g} s (unit bound)"
            finally:
                with self.lock:
                    self.procs.discard(proc)
            kill_group(proc)  # anything the run left behind in its group
        seconds = time.monotonic() - t0
        res = parse_junit(junit)
        if code not in (None, 0, 5):
            status = f"exit {code}"
        if code == 5:
            status = "no tests"
        ok = status in ("ok", "no tests")
        if ok and not self.args.keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        res.update(status=status, seconds=round(seconds, 1), exit=code, log=str(log),
                   tmp=None if ok and not self.args.keep_tmp else str(tmp))
        unit.result = res
        self.report_line(unit)

    def report_line(self, unit: Unit) -> None:
        r = unit.result
        elapsed = time.monotonic() - self.started
        with self.lock:
            print(f"[{elapsed:7.1f}s] {r['status']:>10}  {r['seconds']:7.1f}s  "
                  f"{r['passed']:4d} passed {r['failed']:3d} failed {r['errors']:3d} errors "
                  f"{r['skipped']:4d} skipped  {unit.phase.name}:{unit.name}", flush=True)

    def worker(self, q: queue.Queue) -> None:
        while not self.stop.is_set():
            try:
                unit = q.get_nowait()
            except queue.Empty:
                return
            wall = self.args.wall or self.tier.wall_s
            if time.monotonic() - self.started > wall:
                unit.result = {"status": f"not run (tier wall bound {wall:g} s)",
                               "seconds": 0.0, "passed": 0, "failed": 0, "errors": 0,
                               "skipped": 0, "failures": [], "tests": []}
                continue
            sem = self.phase_sems.get(unit.phase.name)
            if sem is not None:
                with sem:
                    self.run_unit(unit)
            else:
                self.run_unit(unit)

    def run(self, units: list[Unit], jobs: int) -> None:
        q: queue.Queue = queue.Queue()
        for u in lpt_order(units):
            q.put(u)
        threads = [threading.Thread(target=self.worker, args=(q,), daemon=True)
                   for _ in range(max(1, jobs))]
        for t in threads:
            t.start()
        try:
            for t in threads:
                while t.is_alive():
                    t.join(0.5)
        except KeyboardInterrupt:
            self.stop.set()
            with self.lock:
                procs = list(self.procs)
            for p in procs:
                kill_group(p)
            raise


def _slug(unit: Unit) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{unit.phase.name}-{unit.name}")


def audit_findings(log_dir: Path) -> list[dict]:
    """Tests that started a tool without a marker of its cost class (or a heavier one)."""
    ok_for = {"vendor": {"vendor"}, "sim": {"sim", "slow_sim", "vendor"},
              "eda": {"eda", "sim", "slow_sim", "vendor"}}
    seen: dict[tuple[str, str], dict] = {}
    for f in sorted((log_dir / "audit").glob("*.jsonl")):
        for ln in f.read_text().splitlines():
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not set(row["marks"]) & ok_for[row["class"]]:
                seen.setdefault((row["nodeid"], row["tool"]), row)
    return list(seen.values())


def build_units(tier: Tier, args: argparse.Namespace, envs: dict[str, dict[str, str]],
                files: list[str], history: dict[str, float], scratch: Path,
                skipped: list[dict] | None = None, pythons: dict[str, str] | None = None,
                not_run: dict[str, str] | None = None,
                failed: dict[str, str] | None = None) -> list[Unit]:
    """The units of each phase, each collected by its phase's interpreter (``pythons``,
    else ``--python``); a phase in ``not_run`` gets none. Files skipped whole at collection
    are appended to ``skipped`` (phase, file, reason)."""
    units: list[Unit] = []
    for phase in tier.phases:
        if phase.name in (not_run or {}) or phase.name in (failed or {}):
            continue
        skips: dict[str, str] = {}
        python = (pythons or {}).get(phase.name, args.python)
        selected = collect(python, phase.expr, files, envs[phase.name], scratch, skips)
        if skipped is not None:
            skipped.extend({"phase": phase.name, "file": f, "reason": why}
                           for f, why in sorted(skips.items()))
        for fname, tests in sorted(selected.items()):
            ids = list(tests)
            hint = sum(history.get(i, estimate(m)) for i, m in tests.items())
            chunk = args.chunk_s or tier.chunk_s
            for u in split_units(fname, ids, hint, chunk):
                u.phase = phase
                units.append(u)
    return units


def load_history(path: str | None) -> dict[str, float]:
    """Seconds per test id from an earlier run's summary.json."""
    if not path:
        return {}
    data = json.loads(Path(path).read_text())
    return {t["id"]: float(t["seconds"]) for t in data.get("tests", [])}


def summarize(tier: Tier, units: list[Unit], log_dir: Path, wall: float, jobs: int,
              load: tuple[float, float, float],
              skipped_files: list[dict] | None = None,
              not_run: dict[str, str] | None = None,
              failed: dict[str, str] | None = None) -> tuple[dict, str]:
    not_run, failed = dict(not_run or {}), dict(failed or {})
    tot = {k: sum(u.result.get(k, 0) for u in units)
           for k in ("passed", "failed", "errors", "skipped")}
    bad = [u for u in units if u.result.get("status") not in ("ok", "no tests")]
    findings = audit_findings(log_dir)
    summary = {
        "tier": tier.name, "purpose": tier.purpose, "expr": tier.expr,
        "phases": [{"name": p.name, "expr": p.expr, "slot_policy": p.slot_policy,
                    "max_parallel": p.max_parallel,
                    **({"not_run": not_run[p.name]} if p.name in not_run else {}),
                    **({"failed": failed[p.name]} if p.name in failed else {})}
                   for p in tier.phases],
        "jobs": jobs, "wall_s": round(wall, 1), "load_avg_at_start": load,
        "commit": (git_lines("rev-parse", "--short", "HEAD") or ["?"])[0],
        "dirty": bool(git_lines("status", "--porcelain")),
        "totals": tot,
        "ok": not bad and not tot["failed"] and not tot["errors"] and not failed,
        # phases that did not run (ok stays true) and phases that could not start (ok is
        # false): read these, not only ok, to know what the result covers
        "not_run": not_run, "phases_failed": failed,
        "units": [{"name": u.name, "file": u.name.split("#")[0], "phase": u.phase.name,
                   "items": u.items, **{k: v for k, v in u.result.items() if k != "tests"}}
                  for u in sorted(units, key=lambda u: -u.result.get("seconds", 0.0))],
        "tests": [t for u in units for t in u.result.get("tests", [])],
        "audit": findings,
        "skipped_at_collection": list(skipped_files or []),
    }
    lines = [f"Tier `{tier.name}` at {summary['commit']}"
             f"{' (dirty tree)' if summary['dirty'] else ''}: wall {wall:.1f} s, -j {jobs}, "
             f"load average at start {load[0]:.1f} / {load[1]:.1f} / {load[2]:.1f} "
             f"({os.cpu_count()} cores)",
             "",
             f"Totals: {tot['passed']} passed, {tot['failed']} failed, {tot['errors']} errors, "
             f"{tot['skipped']} skipped.",
             *[f"Phase `{n}` NOT RUN: {why}" for n, why in not_run.items()],
             *[f"Phase `{n}` FAILED: {why}" for n, why in failed.items()],
             "",
             "| Unit | Phase | Selected | Passed | Failed | Errors | Skipped | Seconds | Status |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for u in summary["units"]:
        lines.append(f"| `{u['name']}` | {u['phase']} | {u['items']} | {u.get('passed', 0)} "
                     f"| {u.get('failed', 0)} | {u.get('errors', 0)} | {u.get('skipped', 0)} "
                     f"| {u.get('seconds', 0.0):.1f} | {u.get('status', '?')} |")
    fails = [f for u in units for f in u.result.get("failures", [])]
    if fails:
        lines += ["", "Failing tests:", ""]
        lines += [f"- `{f['id']}`: {f['message']}" for f in fails]
    if summary["skipped_at_collection"]:
        lines += ["", "Files skipped whole at collection (no test of theirs ran):", ""]
        lines += [f"- {s['phase']}: `{s['file']}`: {s['reason']}"
                  for s in summary["skipped_at_collection"]]
    if findings:
        lines += ["", "Tool audit (tool started without the marker of its class):", ""]
        lines += [f"- `{f['nodeid']}` started `{f['tool']}` ({f['class']}), marks "
                  f"{f['marks'] or 'none'}" for f in findings]
    return summary, "\n".join(lines) + "\n"


def _phase_what(ph: Phase, python: str | None = None) -> str:
    hidden = [w for w, on in (("tools", ph.hide_tools), ("injector", ph.hide_injector),
                              ("runner-absent packages", bool(ph.hide_modules))) if on]
    what = [f"{' and '.join(hidden)} hidden"] if hidden else []
    if ph.hosted:
        what.insert(0, f"Python {HOSTED_PYTHON} as the hosted runner, login runner, empty "
                       f"HOME{f', {python}' if python else ''}")
    return f" ({'; '.join(what)})" if what else ""


def phase_lines(tier: Tier, units: list[Unit], skipped_files: list[dict],
                not_run: dict[str, str] | None = None,
                pythons: dict[str, str] | None = None,
                failed: dict[str, str] | None = None) -> list[str]:
    """One line per phase of a tier of several: its result and the unit time it took,
    NOT RUN and why (a hosted phase with no interpreter: never silently absent), or FAILED
    and why (its interpreter is not the runner's)."""
    if len(tier.phases) <= 1:
        return []
    out = []
    for ph in tier.phases:
        what = _phase_what(ph, (pythons or {}).get(ph.name))
        if ph.name in (not_run or {}):
            out.append(f"  phase {ph.name}{what}: NOT RUN: {(not_run or {})[ph.name]}")
            continue
        if ph.name in (failed or {}):
            out.append(f"  phase {ph.name}{what}: FAILED: {(failed or {})[ph.name]}")
            continue
        us = [u for u in units if u.phase is ph]
        n = {k: sum(u.result.get(k, 0) for u in us) for k in ("passed", "failed",
                                                              "errors", "skipped")}
        sec = sum(u.result.get("seconds", 0.0) for u in us)
        nfiles = sum(1 for s in skipped_files if s["phase"] == ph.name)
        out.append(f"  phase {ph.name}{what}: "
                   f"{n['passed']} passed, {n['failed']} failed, {n['errors']} errors, "
                   f"{n['skipped']} skipped"
                   f"{f', {nfiles} files skipped at collection' if nfiles else ''}; "
                   f"{sec:.0f} s of unit time")
    return out


def result_line(tier: Tier, summary: dict, wall: float,
                not_run: dict[str, str] | None = None,
                failed: dict[str, str] | None = None) -> str:
    """The tier's last line; a phase NOT RUN is named on it (it does not fail the tier),
    and so is a phase that FAILED to start (it does: ``summary["ok"]`` is false)."""
    t = summary["totals"]
    line = (f"tier {tier.name}: {'OK' if summary['ok'] else 'FAILED'}: {t['passed']} passed, "
            f"{t['failed']} failed, {t['errors']} errors, {t['skipped']} skipped in "
            f"{wall:.1f} s")
    for name in (not_run or {}):
        line += f"; phase {name} NOT RUN (see its line above)"
    for name in (failed or {}):
        line += f"; phase {name} FAILED to start (see its line above)"
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, help=f"one of {', '.join(TIERS)}")
    ap.add_argument("-j", "--jobs", type=int, help="parallel units (default: the tier's)")
    ap.add_argument("--files", nargs="+", help="test files (or test ids) to run")
    ap.add_argument("--touched", action="store_true",
                    help="only test files this branch or the working tree touched")
    ap.add_argument("--base", default="next", help="base branch for --touched")
    ap.add_argument("--log-dir", help="keep logs, junit files and summary.{json,md} here")
    ap.add_argument("--history", help="summary.json of an earlier run: per-file seconds for "
                    "the longest-first order")
    ap.add_argument("--python", default=sys.executable, help="interpreter to run pytest")
    ap.add_argument("--slot-wait", type=float, default=120.0,
                    help="ASP_SLOT_WAIT_S for vendor tests (default 120)")
    ap.add_argument("--asic-route", action="store_true",
                    help="nightly: also run the ORFS place-and-route tests (ASP_ASIC_FLOW=1)")
    ap.add_argument("--test-timeout", type=float, help="per-test bound, seconds")
    ap.add_argument("--unit-timeout", type=float, help="per-unit bound, seconds")
    ap.add_argument("--wall", type=float, help="start no unit after this many seconds")
    ap.add_argument("--chunk-s", type=float, help="split files estimated above this")
    ap.add_argument("--keep-tmp", action="store_true", help="keep passing units' TMPDIRs")
    ap.add_argument("--no-audit", action="store_true", help="no tool audit")
    ap.add_argument("--hide-injector", action="store_true",
                    help="run as without the torch-model-injector (as a fresh clone or a "
                    "hosted runner may be): its files and tests skip")
    ap.add_argument("--plan", action="store_true", help="print the units and stop")
    ap.add_argument("--pytest-arg", action="append", default=[],
                    help="passed to every pytest process (repeatable)")
    args = ap.parse_args(argv)
    tier = TIERS[resolve_tier(args.tier)]
    jobs = args.jobs or tier.jobs

    own_log = args.log_dir is None
    log_dir = Path(args.log_dir or tempfile.mkdtemp(prefix=f"asp-tests-{tier.name}-")).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("ASP_TEST_TOOL_AUDIT", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
          if p and Path(p).resolve() != ROOT]
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *pp])
    envs = phase_envs(tier, env, log_dir, args)
    pythons, not_run, failed = resolve_hosted(tier, env, envs, log_dir)
    if tier.hide_tools:
        env = dict(envs[tier.phases[0].name])

    if args.touched:
        changed = changed_files(args.base)
        files = touched_files(args.base, changed)
        if args.files:
            files = sorted(set(files) | set(args.files))
        if not files:
            if not changed:
                print(f"nothing changed against {args.base}")
                return 0
            print(f"no test file names any of the {len(changed)} changed file(s) "
                  f"({', '.join(sorted(changed)[:8])}{', ...' if len(changed) > 8 else ''}): "
                  "nothing was run; run the tier without --touched")
            return 1
    else:
        files = args.files or ["tests"]
    skipped_files: list[dict] = []
    units = build_units(tier, args, envs, files, load_history(args.history), log_dir,
                        skipped_files, pythons, not_run, failed)
    loads = lpt_loads(units, jobs)
    print(f"tier {tier.name}: {sum(u.items for u in units)} tests in {len(units)} units, "
          f"-j {jobs}, estimated wall {max(loads) if loads else 0:.0f} s; logs {log_dir}",
          flush=True)
    if args.plan:
        for u in lpt_order(units):
            print(f"  {u.hint:8.1f}s  {u.items:4d}  {u.phase.name}:{u.name}")
        for name, why in not_run.items():
            print(f"  phase {name}: NOT RUN: {why}")
        for name, why in failed.items():
            print(f"  phase {name}: FAILED: {why}")
        if own_log:
            shutil.rmtree(log_dir, ignore_errors=True)
        return 1 if failed else 0

    load = os.getloadavg()
    t0 = time.monotonic()
    runner = Runner(tier, args, log_dir, env, envs, pythons)
    try:
        runner.run(units, jobs)
    except KeyboardInterrupt:
        print("interrupted; unit processes killed", file=sys.stderr)
        return 130
    wall = time.monotonic() - t0
    summary, md = summarize(tier, units, log_dir, wall, jobs, load, skipped_files, not_run,
                            failed)
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (log_dir / "summary.md").write_text(md)
    print()
    print("slowest units:")
    for u in summary["units"][:5]:
        print(f"  {u.get('seconds', 0.0):8.1f}s  {u['phase']}:{u['name']}")
    fails = [f for u in units for f in u.result.get("failures", [])]
    for f in fails:
        print(f"FAILED {f['id']}: {f['message']}")
    for u in units:
        if u.result.get("status") not in ("ok", "no tests"):
            print(f"UNIT {u.phase.name}:{u.name}: {u.result.get('status')} "
                  f"(log {u.result.get('log')})")
            if own_log and u.result.get("log"):
                tail = Path(u.result["log"]).read_text(errors="replace").splitlines()[-30:]
                print("\n".join("    " + ln for ln in tail))
    for f in summary["audit"]:
        print(f"AUDIT {f['nodeid']} "
              + ("tried to start (blocked)" if f.get("blocked") else "started")
              + f" {f['tool']} ({f['class']}) with marks {f['marks'] or 'none'}")
    for s in skipped_files:
        print(f"SKIPPED FILE {s['phase']}:{s['file']}: {s['reason']}")
    for line in phase_lines(tier, units, skipped_files, not_run, pythons, failed):
        print(line)
    print(result_line(tier, summary, wall, not_run, failed))
    if own_log:
        shutil.rmtree(log_dir, ignore_errors=True)
    if not summary["ok"]:
        kept = [u.result["tmp"] for u in units if u.result.get("tmp")]
        if kept:
            print(f"kept for inspection (delete when done): {' '.join(kept)}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
