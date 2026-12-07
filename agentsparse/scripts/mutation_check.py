#!/usr/bin/env python3
"""A standing mutation check of the merge tier (docs/testing.md, "Mutation check").

    python scripts/mutation_check.py                 # every mutant in MUTANTS
    python scripts/mutation_check.py --only M-PY-5 M-LIB-5
    python scripts/mutation_check.py --list

Copies this tree (the files git tracks plus untracked, not ignored ones, as they are in
the working tree) to a scratch directory, then for each mutant of the fixed list below:
checks that its original text occurs exactly once in its file, runs the mutant's tests
unmutated (the control: they must pass), writes the mutated text, runs the tests with the
merge tier's marker selection and per-test bound, and restores the file. Verdicts, read
from the run's junit file: KILLED when a test failed on behaviour and none errored (the
failing test is named); BUILD when the only failures are a simulation that did not build
(a Verilator warning: not a behavioural kill); SURVIVED when the tests pass; ERROR on a
test error; TIMEOUT past the bound (its process group killed); NOT RUN when every test
skipped; STALE when its original text is gone (the list needs updating); BROKEN when its
control does not pass. A survivor the list marks ``known`` (with its reason) reads KNOWN
and is listed apart. Exit 0 only when every other mutant was killed. Standard library only;
not part of any tier (the merge tier's tests twice per mutant, 15 minutes or so in all).
The copy has no sibling injector checkout: ``ASP_INJECTOR`` is set for its tests from
this tree's sibling (or a worktree's main checkout's) when it is unset, and said; with
none found the check stops before copying, naming the variable to set.

Each entry is a realistic, reviewed fault naming the tests expected to catch it: an outside
review of 2026-11-24 (ids M-*) and the fixes after it (ids F-*).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mutants import MUTANTS, Mutant  # noqa: E402,F401  (the reviewed list)
from run_tests import TIERS, kill_group  # noqa: E402  (the merge tier's selection)

MERGE = TIERS["merge"]
MERGE_EXPR = MERGE.phases[0].expr


INJECTOR_ENV = "ASP_INJECTOR"  # agentsparse.bridge.injector.ENV (stdlib only here)
EXTRA_ENV: dict[str, str] = {}  # what main() adds to the copy's test environment


def _is_injector(path: Path) -> bool:
    return (path / "torch_model_injector" / "__init__.py").is_file()


def injector_checkout(root: Path) -> tuple[Path | None, str]:
    """The injector checkout the copy's tests should import, and where it came from: the
    scratch copy has no sibling ``torch-model-injector`` (``bridge.injector`` looks beside
    the checkout it runs from), so a test that needs it would read BROKEN. ``$ASP_INJECTOR``
    when set; else the sibling of this source tree; else, for a git worktree, the sibling
    of its main checkout. ``(None, why)`` when none is found or the variable names no
    checkout."""
    env = os.environ.get(INJECTOR_ENV)
    if env:
        p = Path(env).expanduser()
        return (p, f"${INJECTOR_ENV}") if _is_injector(p) else (
            None, f"${INJECTOR_ENV}={env} is not a torch-model-injector checkout")
    beside = [root]
    out = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute",
                          "--git-common-dir"], capture_output=True, text=True)
    if out.returncode == 0 and out.stdout.strip():
        beside.append(Path(out.stdout.strip()).parent)  # <main checkout>/.git: a worktree's
    tried = []
    for tree in dict.fromkeys(t.resolve() for t in beside):
        p = tree.parent / "torch-model-injector"
        if _is_injector(p):
            return p.resolve(), f"the checkout beside {tree}"
        tried.append(str(p))
    return None, ("no torch-model-injector checkout beside this tree (tried "
                  + ", ".join(tried) + ")")


def copy_tree(dst: Path) -> None:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others",
                          "--exclude-standard"], capture_output=True, check=True).stdout
    for rel in filter(None, out.decode().split("\0")):
        if (ROOT / rel).is_file():  # not deleted in the working tree
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst / rel)


@dataclass
class Outcome:
    """One pytest run, read from its junit file."""
    passed: int = 0
    errors: int = 0
    timeout: bool = False
    failing: list[str] = field(default_factory=list)  # ids of behavioural failures
    build: list[str] = field(default_factory=list)  # ids failing only to build or lint
    seconds: float = 0.0


# A simulation that never ran: Verilator stopped on a warning or error while building.
BUILD_FAILURE = re.compile(r"Exiting due to \d+ (warning|error)")


def read_junit(path: Path, out: Outcome) -> None:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return
    for case in root.iter("testcase"):
        tid = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("error") is not None:
            out.errors += 1
        elif (f := case.find("failure")) is not None:
            text = (f.get("message") or "") + (f.text or "")
            (out.build if BUILD_FAILURE.search(text) else out.failing).append(tid)
        elif case.find("skipped") is None:
            out.passed += 1


def run_tests(copy: Path, tests: tuple[str, ...], python: str, timeout: float) -> Outcome:
    """The tests on ``copy`` with the merge tier's selection and per-test bound, in their
    own session; the whole process group is killed on ``timeout``."""
    env = dict(os.environ, **EXTRA_ENV, PYTHONPATH=str(copy), PYTHONDONTWRITEBYTECODE="1",
               ASP_SLOT_POLICY="forbid", ASP_TEST_TIMEOUT_S=str(MERGE.test_timeout_s))
    env.pop("ASP_TEST_TOOL_AUDIT", None)
    out = Outcome()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="asp-mut-") as tmp:
        junit = Path(tmp) / "junit.xml"
        cmd = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", MERGE_EXPR,
               f"--junitxml={junit}", f"--basetemp={tmp}/pt", *tests]
        with open(Path(tmp) / "log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=copy, env={**env, "TMPDIR": tmp},
                                    stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                out.timeout = True
            kill_group(proc)  # on a timeout, and anything the run left in its group
        read_junit(junit, out)
    out.seconds = time.monotonic() - t0
    return out


def verdict(o: Outcome) -> tuple[str, str]:
    """KILLED only when a test failed on behaviour and none errored; a failure to build
    (a Verilator warning) is BUILD, not a kill; nothing run (all skipped) is NOT RUN."""
    if o.timeout:
        return "TIMEOUT", "the tests ran past the bound (process group killed)"
    if o.errors:
        return "ERROR", f"{o.errors} test error(s): no verdict"
    if o.failing:
        return "KILLED", f"failed: {', '.join(o.failing[:3])}"
    if o.build:
        return "BUILD", f"failed to build only: {', '.join(o.build[:3])}"
    if o.passed:
        return "SURVIVED", f"{o.passed} passed"
    return "NOT RUN", "no test ran (skipped or not selected)"


def check(m: Mutant, copy: Path, python: str, timeout: float,
          controls: dict[tuple[str, ...], Outcome]) -> tuple[str, str, float]:
    path = copy / m.file
    text = path.read_text()
    n = text.count(m.orig)
    if n != 1:
        return "STALE", f"original text found {n} times in {m.file}", 0.0
    if m.tests not in controls:
        controls[m.tests] = run_tests(copy, m.tests, python, timeout)
    v, why = verdict(controls[m.tests])
    if v != "SURVIVED":
        return ("NOT RUN" if v == "NOT RUN" else "BROKEN"), f"control: {v}, {why}", 0.0
    path.write_text(text.replace(m.orig, m.mut))
    try:
        o = run_tests(copy, m.tests, python, timeout)
    finally:
        path.write_text(text)
    return (*verdict(o), o.seconds)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", metavar="ID", help="these mutants only")
    ap.add_argument("--list", action="store_true", help="print the mutants and stop")
    ap.add_argument("--scratch", help="copy the tree here (default: a temporary directory)")
    ap.add_argument("--python", default=sys.executable, help="interpreter to run pytest")
    ap.add_argument("--timeout", type=float, default=900.0, help="per pytest run, seconds")
    args = ap.parse_args(argv)
    chosen = [m for m in MUTANTS if not args.only or m.id in args.only]
    if unknown := set(args.only or ()) - {m.id for m in MUTANTS}:
        raise SystemExit(f"no mutant {', '.join(sorted(unknown))}")
    if args.list:
        for m in chosen:
            print(f"{m.id:9s} {m.file}: {m.orig.strip()!r} -> {m.mut.strip()!r}"
                  f"  [{' '.join(m.tests)}]")
        return 0
    injector, where = injector_checkout(ROOT)
    if injector is None:
        print(f"mutation_check: {where}. The copy has no sibling injector, so a mutant whose "
              f"tests import it would read BROKEN: set {INJECTOR_ENV} to a "
              "torch-model-injector checkout and run again.", file=sys.stderr)
        return 2
    if not os.environ.get(INJECTOR_ENV):
        print(f"{INJECTOR_ENV} was not set: the tests use {injector} ({where})", flush=True)
    EXTRA_ENV[INJECTOR_ENV] = str(injector)  # run_tests passes it to every pytest run
    copy = Path(args.scratch or tempfile.mkdtemp(prefix="asp-mutcopy-")).resolve()
    copy.mkdir(parents=True, exist_ok=True)
    copy_tree(copy)
    print(f"{len(chosen)} mutants on a copy of {ROOT} at {copy}", flush=True)
    controls: dict[tuple[str, ...], Outcome] = {}
    verdicts: dict[str, list[str]] = {}
    known: list[str] = []
    try:
        for m in chosen:
            v, line, secs = check(m, copy, args.python, args.timeout, controls)
            if v == "SURVIVED" and m.known:  # accepted for now: reported apart
                known.append(f"  {m.id}: {m.known}")
                v = "KNOWN"
            verdicts.setdefault(v, []).append(m.id)
            print(f"[{m.id}] {v:8s} ({secs:6.1f} s) {line}", flush=True)
    finally:
        if args.scratch is None:
            shutil.rmtree(copy, ignore_errors=True)
    print("; ".join(f"{k} {len(v)}: {' '.join(v)}" for k, v in sorted(verdicts.items())))
    if known:
        print("known survivors (not failures of this run):", *known, sep="\n")
    return 0 if set(verdicts) <= {"KILLED", "KNOWN"} else 1


if __name__ == "__main__":
    sys.exit(main())
