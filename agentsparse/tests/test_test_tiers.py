"""The suite's own tiering (tests/conftest.py, scripts/run_tests.py): markers assigned
from gates and the central map, the forbid policy on unmarked tests, and the runner's
pure parts. No tool is run."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from agentsparse.hwtools import slots

ROOT = Path(__file__).resolve().parents[1]


def _runner():
    spec = importlib.util.spec_from_file_location("run_tests", ROOT / "scripts" / "run_tests.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_tests"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_unmarked_tests_run_under_forbid():
    assert os.environ["ASP_SLOT_POLICY"] == "forbid"
    with pytest.raises(slots.SlotForbiddenError, match="docs/testing.md"):
        slots.acquire("vivado")


def test_isolated_slots_fixture_gives_a_private_wait(isolated_slots, monkeypatch):
    monkeypatch.setenv(slots.ENV, "1")
    with slots.vendor_slot("stand-in") as s:
        assert s.path.parent == isolated_slots
    assert slots.policy() == "wait" and slots.wait_bound() == 60.0


class _Item:
    """The parts of a pytest item that conftest.tier_marks reads."""

    def __init__(self, file: str, name: str, *marks):
        self.path = Path("tests") / file
        self.name = name
        self.originalname = name.split("[")[0]
        self._marks = list(marks)

    def iter_markers(self, name=None):
        return (m for m in self._marks if name is None or m.name == name)

    def get_closest_marker(self, name):
        return next(self.iter_markers(name), None)


def _gate(reason):
    return pytest.mark.skipif(False, reason=reason).mark


def test_markers_from_gates_map_and_smokes():
    import asp_suite_conftest as conftest  # tests/conftest.py, whatever ran before

    def marks(*a):
        return sorted(conftest.tier_marks(_Item(*a)))

    assert marks("test_x.py", "t", _gate("Vivado (xsim) or Verilator not installed")) == \
        ["vendor"]
    assert marks("test_x.py", "t", _gate("verilator / cocotb not available")) == ["eda", "sim"]
    assert marks("test_x.py", "t", _gate("yosys not installed")) == ["eda"]
    assert marks("test_x.py", "t", _gate("Graphviz dot not installed")) == []
    assert marks("test_x.py", "t") == []
    assert marks("test_x.py", "t", pytest.mark.sim.mark, _gate("yosys not installed")) == []
    assert marks("test_x.py", "t", pytest.mark.hardware.mark) == ["slow_sim"]
    sim = _gate("simulator absent: ")
    assert marks("test_harness_sim.py", "test_module_testbench[mp_passthrough]", sim) == ["sim"]
    assert marks("test_harness_sim.py", "test_module_testbench[mp_drain]", sim) == ["slow_sim"]
    assert marks("test_mem_ctrl_sim.py", "test_controller_rtl_lints_clean", sim) == ["eda"]
    assert marks("test_asic.py", "test_generate_macros") == ["vendor"]


def test_every_smoke_and_explicit_name_exists():
    """A renamed test must not silently leave the map (and so drop out of a tier)."""
    import asp_suite_conftest as conftest  # tests/conftest.py, whatever ran before

    names = set()
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        for line in f.read_text().splitlines():
            if line.startswith("def test_"):
                names.add((f.name, line[4:].split("(")[0]))
    for fname, tests in conftest.EXPLICIT.items():
        for t in tests:
            assert (fname, t.split("[")[0]) in names, (fname, t)
    for fname, tests in conftest.SIM_SMOKES.items():
        for t in tests:
            assert (fname, t.split("[")[0]) in names, (fname, t)


def test_tier_expressions_partition_the_markers():
    rt = _runner()
    assert set(rt.TIERS) == {"ci", "merge", "nightly", "card"}
    ci, merge = rt.TIERS["ci"].expr, rt.TIERS["merge"].phases[0].expr
    for marker in ("sim", "slow_sim", "eda", "vendor", "card", "gpu", "hardware"):
        assert f"not {marker}" in ci
    assert "not sim" not in merge and "not eda" not in merge and "not vendor" in merge
    assert rt.TIERS["ci"].slot_policy == rt.TIERS["merge"].slot_policy == "forbid"
    assert rt.resolve_tier("t1") == "merge"


def test_the_merge_tier_runs_the_ci_selection_with_tools_hidden():
    """2026-11-25: the ci tier failed 36 tests on next while every merge gate passed (they
    started Verilator or read a site key with no marker). The merge tier now runs the ci
    tier's selection again as its own phase, tools hidden as the ci tier hides them."""
    rt = _runner()
    ci = rt.TIERS["ci"]
    hidden = [p for p in rt.TIERS["merge"].phases if p.hide_tools]
    assert [(p.name, p.expr, p.slot_policy) for p in hidden] == \
        [("ci", ci.phases[0].expr, "forbid"), ("hosted", ci.phases[0].expr, "forbid")]
    assert ci.hide_tools and not rt.TIERS["merge"].hide_tools  # the merge phase keeps them


def test_a_unit_of_the_hidden_ci_phase_runs_with_no_tool_and_an_empty_site(tmp_path):
    """The hidden environment reached only collection; the units of the merge
    tier's ci phase ran with Verilator on PATH and the real site file."""
    import argparse
    import json

    rt = _runner()
    tools = tmp_path / "toolbin"
    tools.mkdir()
    (tools / "verilator").write_text("#!/bin/sh\n")
    (tools / "verilator").chmod(0o755)
    plain = tmp_path / "plainbin"
    plain.mkdir()
    base = {"PATH": f"{tools}:{plain}", "AGENTSPARSE_SITE": str(tmp_path / "real_site.json")}
    args = argparse.Namespace(asic_route=False, slot_wait=120, test_timeout=None,
                              no_audit=True)
    merge = rt.TIERS["merge"]
    envs = rt.phase_envs(merge, base, tmp_path, args)
    runner = rt.Runner(merge, args, tmp_path, base, envs)
    by = {p.name: p for p in merge.phases}
    hid = runner.unit_env(rt.Unit("test_x.py", [], 1.0, phase=by["ci"]), tmp_path)
    assert str(tools) not in hid["PATH"].split(":") and str(plain) in hid["PATH"]
    assert json.loads(Path(hid["AGENTSPARSE_SITE"]).read_text()) == {}
    seen = runner.unit_env(rt.Unit("test_x.py", [], 1.0, phase=by["merge"]), tmp_path)
    assert str(tools) in seen["PATH"] and seen["AGENTSPARSE_SITE"] == base["AGENTSPARSE_SITE"]
    # 2026-11-26: the ci phase also runs as without the injector (a fresh clone, a hosted
    # runner); the merge phase keeps it
    assert hid[rt.HIDE_INJECTOR_ENV] == "1" and rt.HIDE_INJECTOR_ENV not in seen
    # and the Python packages the workstation has and a hosted runner does not
    assert "cocotb" in hid[rt.HIDE_MODULES_ENV].split(",") and rt.HIDE_MODULES_ENV not in seen


def test_the_runner_and_the_conftest_agree_on_the_injector_names():
    import asp_suite_conftest as conftest  # tests/conftest.py, whatever ran before

    rt = _runner()
    assert (rt.HIDE_INJECTOR_ENV, rt.SKIPS_ENV, rt.HIDE_MODULES_ENV) == \
        (conftest.HIDE_INJECTOR_ENV, conftest.SKIPS_ENV, conftest.HIDE_MODULES_ENV)
    for f in conftest.INJECTOR_FILES:  # a renamed file must not silently leave the list
        assert (ROOT / "tests" / f).is_file(), f


def test_a_hidden_injector_skips_its_files_at_collection_and_says_so(tmp_path):
    """Without the injector, a file that imports it is skipped whole at collection (not a
    collection error, which stopped the whole ci run of a fresh clone), and the runner
    names it with the reason; a file that does not need it is collected as before."""
    rt = _runner()
    env = dict(os.environ, PYTHONPATH=str(ROOT), **{rt.HIDE_INJECTOR_ENV: "1"})
    skips: dict[str, str] = {}
    got = rt.collect(sys.executable, rt.CI_EXPR,
                     ["tests/test_bridge.py", "tests/test_bridge_injector.py"], env, tmp_path,
                     skips)
    assert list(got) == ["test_bridge_injector.py"]
    assert skips == {"test_bridge.py": "needs the torch-model-injector (hidden: "
                                       f"{rt.HIDE_INJECTOR_ENV}=1)"}


def test_lpt_schedule_puts_long_units_first_and_balances():
    rt = _runner()
    units = [rt.Unit(name=f"u{i}", args=[f"u{i}"], hint=h)
             for i, h in enumerate([10, 300, 5, 290, 20, 1])]
    order = rt.lpt_order(units)
    assert [u.hint for u in order][:2] == [300, 290]
    loads = rt.lpt_loads(units, 2)
    assert max(loads) - min(loads) <= 30


def test_split_large_file_into_chunks():
    rt = _runner()
    ids = [f"tests/test_big.py::test_x[{i}]" for i in range(10)]
    units = rt.split_units("test_big.py", ids, hint=1000.0, chunk_s=300.0)
    assert len(units) == 4 and sum(len(u.args) for u in units) == 10
    assert all(abs(u.hint - 250.0) < 1e-9 for u in units)
    assert rt.split_units("test_small.py", ids[:2], hint=10.0, chunk_s=300.0)[0].args == \
        ["tests/test_small.py"]


def test_sanitized_path_drops_tool_directories(tmp_path):
    rt = _runner()
    eda = tmp_path / "eda"
    eda.mkdir()
    (eda / "yosys").write_text("")
    plain = tmp_path / "plain"
    plain.mkdir()
    path = os.pathsep.join([str(eda), str(plain)])
    assert rt.sanitized_path(path) == str(plain)


# ── --touched: every changed file of the package selects tests ─────────────────────────


def test_touched_selects_tests_for_package_files_that_are_not_modules():
    rt = _runner()
    # changed path -> a test file that exercises it (found by reading the tests, not the
    # runner); before the fix each of these selected nothing and the run exited 0
    cases = {"agentsparse/results/schema.json": "tests/test_results.py",
             "agentsparse/export/data/tapa_example.cpp": "tests/test_export.py",
             "agentsparse/verify/props/asp_stream_in_chk.sv": "tests/test_port_checks.py",
             "agentsparse/runtime/__init__.py": "tests/test_runtime_engines.py",
             "agentsparse/harness/lib/fv/asp_fifo_props.sv": "tests/test_harness_sim.py",
             "scripts/run_tests.py": "tests/test_test_tiers.py",
             "scripts/mutation_check.py": "tests/test_test_tiers.py",
             "scripts/mutants.py": "tests/test_test_tiers.py",
             "tests/data/xclbin/opspa4.info.txt": "tests/test_foreign_xclbin.py"}
    for changed, test in cases.items():
        assert (ROOT / changed).is_file() and (ROOT / test).is_file(), (changed, test)
        assert test in rt.touched_files("next", {changed}), changed


UNNAMED = "prompts/" + "no_test_" + "names_this.txt"  # split: this file must not name it


def _git(repo: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    *args], check=True, capture_output=True)


def test_changed_files_reads_staged_unstaged_untracked_and_renamed_edits(tmp_path):
    """Through a real repository: an unstaged edit (status `` M``, a blank first column),
    a staged one, an untracked file in a new directory, a staged rename, and a commit on
    the branch. Before the fix the unstaged path came out as ``gentsparse/...``."""
    rt = _runner()
    repo = tmp_path / "r"
    for f in ("agentsparse/memplan/place.py", "agentsparse/results/schema.json",
              "docs/old.md", "README.md"):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text("x\n")
    _git(repo, "init", "-q", "-b", "next")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "wp")
    (repo / "README.md").write_text("y\n")
    _git(repo, "commit", "-q", "-am", "on the branch")
    (repo / "agentsparse/memplan/place.py").write_text("y\n")  # unstaged
    (repo / "agentsparse/results/schema.json").write_text("y\n")
    _git(repo, "add", "agentsparse/results/schema.json")  # staged
    (repo / "tests/fixtures/lint/bad_S1").mkdir(parents=True)
    (repo / "tests/fixtures/lint/bad_S1/x.sv").write_text("y\n")  # untracked, new dir
    _git(repo, "mv", "docs/old.md", "docs/new name.md")  # staged rename, a space
    got = rt.changed_files("next", root=repo)
    assert got == {"README.md", "agentsparse/memplan/place.py",
                   "agentsparse/results/schema.json", "tests/fixtures/lint/bad_S1/x.sv",
                   "docs/new name.md"}
    sel = rt.touched_files("next", got)
    for test in ("tests/test_memplan.py", "tests/test_results.py",
                 "tests/test_doc_signatures.py", "tests/test_lint.py"):
        assert (ROOT / test).is_file() and test in sel, test


def test_touched_maps_docs_and_lint_fixtures():
    rt = _runner()
    page = "docs/" + "no_test_" + "names_this_page.md"  # split: this file must not name it
    assert {"tests/test_doc_signatures.py", "tests/test_guide_style_text.py"} <= set(
        rt.touched_files("next", {page}))
    fixture = "tests/fixtures/lint/" + "bad_S1/" + "no_such_file.sv"
    assert "tests/test_lint.py" in rt.touched_files("next", {fixture})


def test_touched_runs_everything_for_the_suite_config_and_nothing_for_unrelated_files():
    rt = _runner()
    every = sorted(f"tests/{p.name}" for p in (ROOT / "tests").glob("test_*.py"))
    for path in ("tests/conftest.py", "pyproject.toml", "agentsparse/__init__.py"):
        assert rt.touched_files("next", {path}) == every, path
    assert rt.touched_files("next", {UNNAMED}) == []
    assert rt.touched_files("next", {"tests/test_memplan.py"}) == ["tests/test_memplan.py"]


def test_touched_with_changes_but_no_selected_test_fails(monkeypatch, capsys):
    rt = _runner()
    monkeypatch.setattr(rt, "changed_files", lambda base: {UNNAMED})
    assert rt.main(["--tier", "ci", "--touched", "--plan"]) == 1
    assert "nothing was run" in capsys.readouterr().out
    monkeypatch.setattr(rt, "changed_files", lambda base: set())
    assert rt.main(["--tier", "ci", "--touched", "--plan"]) == 0


# ── scripts/mutation_check.py on a toy tree ─────────────────────────────────────────────


def _mutation_check():
    spec = importlib.util.spec_from_file_location("mutation_check",
                                                  ROOT / "scripts" / "mutation_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("run_tests", _runner())
    sys.modules["mutation_check"] = mod
    spec.loader.exec_module(mod)
    return mod


TOY_TESTS = {
    # the toy module's MODE picks how its test reacts to a mutant (written by the test)
    "test_toy.py": "from toy import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    "test_bad.py": "def test_bad():\n    assert False\n",
    "test_mode.py": (
        "import subprocess, sys, time\n\nimport pytest\n\nimport toy\n\n\n"
        "@pytest.fixture\ndef setup():\n    if toy.MODE == 'error':\n"
        "        raise RuntimeError('fixture broke')\n\n\n"
        "def test_mode(setup, tmp_path):\n"
        "    if toy.MODE == 'skip':\n        pytest.skip('no tool')\n"
        "    if toy.MODE == 'env':  # fails (a kill) when the tier's per-test bound is set\n"
        "        import os\n        assert os.environ.get('ASP_TEST_TIMEOUT_S') != '300'\n"
        "    if toy.MODE == 'build':\n"
        "        raise AssertionError('%Warning-WIDTHEXPAND: x\\n%Error: Exiting due to 1 "
        "warning(s)')\n"
        "    if toy.MODE == 'hang':\n"
        "        p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "        (toy.PIDS).write_text(str(p.pid))\n        time.sleep(120)\n"),
}


def test_mutation_check_classifies_and_restores(tmp_path):
    """Every verdict on a toy tree: a behavioural failure is KILLED (and named), a pass
    SURVIVED, a fixture error ERROR (not a kill), a Verilator build stop BUILD (not a kill),
    an all-skipped run NOT RUN, a hang TIMEOUT with its child process killed too."""
    import os
    import time

    mc = _mutation_check()
    pids = tmp_path / "pids"
    (tmp_path / "toy.py").write_text(f"MODE = 'ok'\nPIDS = __import__('pathlib').Path("
                                     f"{str(pids)!r})\n\n\ndef add(a, b):\n    return a + b\n")
    original = (tmp_path / "toy.py").read_text()
    (tmp_path / "tests").mkdir()
    for name, body in TOY_TESTS.items():
        (tmp_path / "tests" / name).write_text(body)
    t, mode = ("tests/test_toy.py",), ("tests/test_mode.py",)
    py, controls = sys.executable, {}

    def run(orig, mut, tests, timeout=120.0):
        return mc.check(mc.Mutant("m", "toy.py", orig, mut, tests), tmp_path, py, timeout,
                        controls)

    v, why, _ = run("a + b", "a - b", t)
    assert v == "KILLED" and "test_add" in why
    assert run("a + b", "b + a", t)[0] == "SURVIVED"  # an equivalent mutant
    assert run("a * b", "a / b", t)[0] == "STALE"
    assert run("a + b", "a - b", ("tests/test_bad.py",))[0] == "BROKEN"
    assert run("MODE = 'ok'", "MODE = 'error'", mode)[0] == "ERROR"
    assert run("MODE = 'ok'", "MODE = 'build'", mode)[0] == "BUILD"
    assert run("MODE = 'ok'", "MODE = 'skip'", mode)[0] == "NOT RUN"
    assert _runner().TIERS["merge"].test_timeout_s == 300
    assert run("MODE = 'ok'", "MODE = 'env'", mode)[0] == "KILLED"  # the bound was set
    assert run("MODE = 'ok'", "MODE = 'hang'", mode, timeout=8.0)[0] == "TIMEOUT"
    child = int(pids.read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):  # the hung test's child went with its group
        os.kill(child, 0)
    assert (tmp_path / "toy.py").read_text() == original


def test_mutation_check_list_is_well_formed():
    mc = _mutation_check()
    ids = [m.id for m in mc.MUTANTS]
    assert len(ids) == len(set(ids))
    for m in mc.MUTANTS:
        assert (ROOT / m.file).is_file() and m.orig != m.mut and m.tests, m.id
        for t in m.tests:
            if t.startswith("tests/"):
                assert (ROOT / t.split("::")[0]).is_file(), (m.id, t)
    assert _runner().TIERS["merge"].phases[0].expr == mc.MERGE_EXPR


def test_the_merge_tier_runs_one_point_of_each_parameter_branch(tmp_path):
    """The engine arrays (N_ENG > 0), RSQRT = 1, PIPE = 1 with
    ACC_W < AW + BW, and the library FIFO, RAM and width adapter's own benches had no
    merge-tier test. One point of each is collected under the merge tier's selection."""
    import json
    import subprocess

    rt = _runner()
    want = {"tests/test_operator_seq.py::test_module_testbench_wide[op_seq-2]",
            "tests/test_operator_seq.py::test_module_testbench_wide[op_seq_walk-4]",
            "tests/test_lib_own.py::test_own_module[asp_fx_stream-1]",
            "tests/test_lib_own.py::test_own_module[asp_mac_lanes_pipe-5]",
            "tests/test_harness_sim.py::test_library[asp_fifo-params1]",
            "tests/test_harness_sim.py::test_library[asp_ram_sdp-params3]",
            "tests/test_harness_sim.py::test_width_adapter_shapes[widths0]",
            "tests/test_harness_sim.py::test_width_adapter_shapes[widths2]"}
    files = sorted({w.split("::")[0] for w in want})
    out = tmp_path / "marks.json"  # tests/conftest.py writes the selected ids here
    p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p",
                        "no:cacheprovider", "-m", rt.TIERS["merge"].expr, *files],
                       cwd=ROOT, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "ASP_TEST_COLLECT_MARKS": str(out)})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    missing = sorted(want - set(json.loads(out.read_text())))
    assert not missing, missing  # collected (and marked) whether or not a simulator is here


def test_mutation_check_reports_known_survivors_apart(tmp_path, monkeypatch, capsys):
    """A survivor the list marks ``known`` reads KNOWN, is listed with its reason and does
    not fail the run; an unmarked survivor does."""
    import shutil

    mc = _mutation_check()
    src = tmp_path / "src"
    (src / "tests").mkdir(parents=True)
    (src / "toy.py").write_text("def add(a, b):\n    return a + b\n")
    (src / "tests" / "test_toy.py").write_text(TOY_TESTS["test_toy.py"])
    monkeypatch.setattr(mc, "copy_tree",
                        lambda dst: shutil.copytree(src, dst, dirs_exist_ok=True))
    monkeypatch.setattr(mc, "injector_checkout", lambda root: (tmp_path, "a test"))
    t = ("tests/test_toy.py",)
    killed = mc.Mutant("k", "toy.py", "a + b", "a - b", t)
    known = mc.Mutant("n", "toy.py", "a + b", "b + a", t, known="equivalent: kept on purpose")
    plain = mc.Mutant("s", "toy.py", "a + b", "b + a", t)
    monkeypatch.setattr(mc, "MUTANTS", (killed, known))
    assert mc.main(["--scratch", str(tmp_path / "c1")]) == 0
    out = capsys.readouterr().out
    assert "KILLED 1: k; KNOWN 1: n" in out and "n: equivalent: kept on purpose" in out
    monkeypatch.setattr(mc, "MUTANTS", (killed, known, plain))
    assert mc.main(["--scratch", str(tmp_path / "c2")]) == 1
    assert "SURVIVED 1: s" in capsys.readouterr().out


def _injector(where: Path) -> Path:
    pkg = where / "torch-model-injector" / "torch_model_injector"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    return pkg.parent


def test_mutation_check_gives_the_copy_the_sibling_injector(tmp_path, monkeypatch, capsys):
    """The scratch copy has no sibling injector checkout (bridge.injector looks beside the
    checkout it runs from), so a mutant whose tests need the injector read BROKEN unless
    ASP_INJECTOR was set by hand. Unset, it is now set from the source tree's sibling (or
    a worktree's main checkout's sibling) and said; with none found the check stops before
    it copies anything, naming the variable."""
    import shutil
    import subprocess

    mc = _mutation_check()
    monkeypatch.delenv("ASP_INJECTOR", raising=False)
    ws = tmp_path / "ws"
    tree, inj = ws / "agentsparse", _injector(ws)
    (tree / "tests").mkdir(parents=True)
    (tree / "toy.py").write_text("def add(a, b):\n    return a + b\n")
    # the copy's test needs the injector, as the bridge tests do
    (tree / "tests" / "test_toy.py").write_text(
        "import os\nfrom pathlib import Path\n\nfrom toy import add\n\n\n"
        "def test_add():\n    inj = Path(os.environ['ASP_INJECTOR'])\n"
        "    assert (inj / 'torch_model_injector' / '__init__.py').is_file()\n"
        "    assert add(2, 3) == 5\n")
    monkeypatch.setattr(mc, "ROOT", tree)
    monkeypatch.setattr(mc, "copy_tree",
                        lambda dst: shutil.copytree(tree, dst, dirs_exist_ok=True))
    monkeypatch.setattr(mc, "MUTANTS", (mc.Mutant("k", "toy.py", "a + b", "a - b",
                                                  ("tests/test_toy.py",)),))
    assert mc.main(["--scratch", str(tmp_path / "c1")]) == 0
    out = capsys.readouterr().out
    assert "KILLED 1: k" in out and "BROKEN" not in out
    assert f"ASP_INJECTOR was not set: the tests use {inj.resolve()}" in out
    assert "ASP_INJECTOR" not in os.environ  # given to the copy's runs, not to this process
    # a git worktree: the checkout beside its main checkout
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q", str(tree)], check=True)
    subprocess.run([*git, "-C", str(tree), "add", "-A"], check=True)
    subprocess.run([*git, "-C", str(tree), "commit", "-qm", "x"], check=True)
    wt = tmp_path / "work" / "pkg" / "agentsparse"
    subprocess.run([*git, "-C", str(tree), "worktree", "add", "-q", str(wt)], check=True,
                   capture_output=True)
    assert mc.injector_checkout(wt) == (inj.resolve(), f"the checkout beside {tree.resolve()}")
    # nothing beside: the check stops before copying, naming the variable
    lone = tmp_path / "lone" / "agentsparse"
    lone.mkdir(parents=True)
    assert mc.injector_checkout(lone)[0] is None
    monkeypatch.setattr(mc, "ROOT", lone)
    monkeypatch.setattr(mc, "copy_tree", lambda dst: pytest.fail("copied"))
    assert mc.main([]) == 2
    assert "set ASP_INJECTOR" in capsys.readouterr().err
    # a variable naming no checkout is refused, one naming a checkout is used as given
    monkeypatch.setenv("ASP_INJECTOR", str(tmp_path / "nothing"))
    assert mc.injector_checkout(tree)[0] is None
    monkeypatch.setenv("ASP_INJECTOR", str(inj))
    assert mc.injector_checkout(lone) == (inj, "$ASP_INJECTOR")


def test_a_hidden_package_reads_as_absent_where_a_file_imports_it(tmp_path):
    """The merge tier's ci phase hides the packages a hosted runner lacks: a file that
    skips without cocotb is skipped at collection there (test_harness_sim_checks.py
    imported cocotb before its importorskip and failed collection on a runner), and the
    files of tests/data (cocotb testbenches) are not collected at all."""
    rt = _runner()
    env = dict(os.environ, PYTHONPATH=str(ROOT), **{rt.HIDE_MODULES_ENV: "cocotb"})
    skips: dict[str, str] = {}
    got = rt.collect(sys.executable, rt.CI_EXPR, ["tests/test_harness_sim_checks.py",
                                                  "tests/test_operator_write_timing.py",
                                                  "tests/data"], env, tmp_path, skips)
    assert list(got) == ["test_operator_write_timing.py"]
    assert list(skips) == ["test_harness_sim_checks.py"] and "cocotb" in \
        skips["test_harness_sim_checks.py"]


# ── the merge tier's hosted phase: the runner's Python, its login, nothing else ─────────


def _fake_python(where: Path, probe: dict) -> Path:
    """A stand-in interpreter (a venv's ``bin/python``) whose probe prints ``probe``."""
    import json

    exe = where / "bin" / "python"
    exe.parent.mkdir(parents=True)
    exe.write_text(f"#!/bin/sh\necho '{json.dumps(probe)}'\n")
    exe.chmod(0o755)
    return exe


def _good_probe(rt) -> dict:
    pins = dict(r.replace(">=", "==").split("==") for r in rt.HOSTED_PIP)
    return {"version": rt.HOSTED_PYTHON + ".9", "agentsparse": str(ROOT / "agentsparse" /
                                                                    "__init__.py"),
            "dists": {**{k: (v if v[0].isdigit() and "." in v else v + ".0")
                         for k, v in pins.items()}, "agentsparse": "0.2.0.dev0"}}


def test_the_merge_tier_runs_the_ci_selection_again_as_the_hosted_runner():
    """2026-11-26: a float sum pinned to the last bit (compensated in 3.12, not in 3.11) and
    the login ``runner`` read as a person's name failed on the hosted runner only; the merge
    tier now runs the ci selection a third time on the runner's Python, as its login."""
    rt = _runner()
    hosted = [p for p in rt.TIERS["merge"].phases if p.hosted]
    assert [(p.name, p.expr, p.slot_policy, p.hide_tools, p.hide_injector)
            for p in hosted] == [("hosted", rt.CI_EXPR, "forbid", True, True)]
    assert not any(p.hosted for t in ("ci", "nightly", "card") for p in rt.TIERS[t].phases)
    assert rt.HOSTED_PYTHON == "3.11"


def test_the_hosted_interpreter_comes_from_the_environment_or_the_site_file(tmp_path):
    rt = _runner()
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    none, why = rt.hosted_python({"AGENTSPARSE_SITE": str(empty)})
    assert none is None and rt.CI_PYTHON_ENV in why and rt.CI_PYTHON_KEY in why
    venv = tmp_path / "venv"
    exe = _fake_python(venv, {})
    site = tmp_path / "site.json"
    site.write_text(f'{{"{rt.CI_PYTHON_KEY}": "{venv}"}}')
    assert rt.hosted_python({"AGENTSPARSE_SITE": str(site)}) == \
        (str(exe), f"site key {rt.CI_PYTHON_KEY} ({site})")  # a venv directory: its python
    other = _fake_python(tmp_path / "other", {})
    assert rt.hosted_python({"AGENTSPARSE_SITE": str(site), rt.CI_PYTHON_ENV: str(other)}) \
        == (str(other), f"${rt.CI_PYTHON_ENV}")  # the variable wins over the site key
    gone, why = rt.hosted_python({rt.CI_PYTHON_ENV: str(tmp_path / "nowhere")})
    assert gone is None and "not an interpreter" in why


def test_the_hosted_interpreter_must_be_the_runners(tmp_path):
    """Its Python version, each pin of the workflow, the package installed, and this
    tree's agentsparse (a venv's own copy would test another tree)."""
    rt = _runner()
    good = _good_probe(rt)
    assert rt.hosted_problems(good) == []
    bad = {**good, "version": "3.12.3",
           "dists": {**good["dists"], "pytest": "8.3.0", "numpy": "1.26.4", "ruff": None,
                     "agentsparse": None},
           "agentsparse": str(tmp_path / "elsewhere" / "agentsparse" / "__init__.py")}
    got = " | ".join(rt.hosted_problems(bad))
    for part in ("Python 3.12.3", "pytest 8.3.0", "numpy 1.26.4", "ruff is not installed",
                 "package is not installed", "not this tree's"):
        assert part in got, part


def test_the_hosted_environment_is_a_service_account_with_nothing_of_the_workstation(
        tmp_path):
    rt = _runner()
    tools = tmp_path / "toolbin"
    tools.mkdir()
    (tools / "verilator").write_text("")
    exe = _fake_python(tmp_path / "venv", {})
    base = {"PATH": f"{tools}:/usr/bin", "USER": "someone", "LOGNAME": "someone",
            "HOME": "/home/someone", "ASP_INJECTOR": "/x", "CONDA_PREFIX": "/c",
            "XILINX_XRT": "/opt/xilinx/xrt", "ASP_VENDOR_JOBS": "0"}
    env = rt.hosted_env(base, str(exe), tmp_path / "home", tmp_path / "empty.json")
    assert (env["USER"], env["LOGNAME"], env["CI"]) == ("runner", "runner", "true")
    assert env["HOME"] == str(tmp_path / "home") and not any((tmp_path / "home").iterdir())
    path = env["PATH"].split(os.pathsep)
    assert path[0] == str(exe.parent) and str(tools) not in path
    assert env["AGENTSPARSE_SITE"] == str(tmp_path / "empty.json")
    assert env["PYTHONPATH"] == str(ROOT)
    assert not {"ASP_INJECTOR", "CONDA_PREFIX", "XILINX_XRT", "ASP_VENDOR_JOBS"} & set(env)


def test_a_hosted_phase_without_its_interpreter_is_not_run_and_says_so(tmp_path, monkeypatch):
    """Never silently absent and never a failure: the phase has its own NOT RUN line, the
    tier's result line names it, summary.json says so at its top, and no unit of it is
    collected."""
    import argparse

    rt = _runner()
    merge = rt.TIERS["merge"]
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    base = {"PATH": "/usr/bin", "AGENTSPARSE_SITE": str(empty)}
    args = argparse.Namespace(asic_route=False, hide_injector=False, python=sys.executable,
                              chunk_s=None)
    envs = rt.phase_envs(merge, base, tmp_path, args)
    pythons, not_run, failed = rt.resolve_hosted(merge, base, envs, tmp_path)
    assert pythons == {} and list(not_run) == ["hosted"] and failed == {}
    collected = []
    monkeypatch.setattr(rt, "collect", lambda py, expr, files, env, scratch, skips=None:
                        collected.append(py) or {})
    assert rt.build_units(merge, args, envs, ["tests"], {}, tmp_path, [], pythons,
                          not_run) == []
    assert len(collected) == 2  # the merge and ci phases only
    lines = rt.phase_lines(merge, [], [], not_run, pythons)
    assert [ln.split(":")[0].split(" (")[0].strip() for ln in lines] == \
        ["phase merge", "phase ci", "phase hosted"]
    assert lines[2].startswith("  phase hosted (Python 3.11") and \
        ": NOT RUN: no Python 3.11 configured" in lines[2]
    summary = {"ok": True, "totals": {"passed": 3, "failed": 0, "errors": 0, "skipped": 0}}
    line = rt.result_line(merge, summary, 1.0, not_run)
    assert line.startswith("tier merge: OK: 3 passed") and "phase hosted NOT RUN" in line
    assert "NOT RUN" not in rt.result_line(merge, summary, 1.0, {})
    full, md = rt.summarize(merge, [], tmp_path, 1.0, 4, (0.0, 0.0, 0.0), [], not_run)
    assert full["ok"] is True and list(full["not_run"]) == ["hosted"]  # readable at the top
    assert full["phases_failed"] == {} and "Phase `hosted` NOT RUN" in md


def test_a_configured_interpreter_that_is_not_the_runners_fails_the_tier(tmp_path,
                                                                         monkeypatch):
    """A configured interpreter that fails the probe (another Python, a
    pin the workflow moved, the package not this tree's) was NOT RUN with exit 0, so a stale
    venv left every gate green. It FAILS the phase and the tier; only "none configured" is
    NOT RUN. A path that is no interpreter fails as well."""
    import argparse

    rt = _runner()
    merge = rt.TIERS["merge"]
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    base = {"PATH": "/usr/bin", "AGENTSPARSE_SITE": str(empty)}
    args = argparse.Namespace(asic_route=False, hide_injector=False, python=sys.executable,
                              chunk_s=None)
    stale = {**_good_probe(rt), "dists": {**_good_probe(rt)["dists"], "pytest": "9.0.0"}}
    for probe, why in (({**_good_probe(rt), "version": "3.12.1"}, "it is Python 3.12.1"),
                       (stale, "pytest 9.0.0")):
        exe = _fake_python(tmp_path / why.replace(" ", "_"), probe)
        envs = rt.phase_envs(merge, base, tmp_path, args)
        pythons, not_run, failed = rt.resolve_hosted(
            merge, {**base, rt.CI_PYTHON_ENV: str(exe)}, envs, tmp_path)
        assert pythons == {} and not_run == {} and why in failed["hosted"]
    _, not_run, failed = rt.resolve_hosted(
        merge, {**base, rt.CI_PYTHON_ENV: str(tmp_path / "nowhere")}, envs, tmp_path)
    assert not_run == {} and "not an interpreter" in failed["hosted"]
    full, md = rt.summarize(merge, [], tmp_path, 1.0, 4, (0.0, 0.0, 0.0), [], {}, failed)
    assert full["ok"] is False and list(full["phases_failed"]) == ["hosted"]
    assert "Phase `hosted` FAILED" in md
    line = rt.result_line(merge, full, 1.0, {}, failed)
    assert line.startswith("tier merge: FAILED") and "phase hosted FAILED" in line
    assert ": FAILED: " in rt.phase_lines(merge, [], [], {}, {}, failed)[2]
    collected = []
    monkeypatch.setattr(rt, "collect", lambda py, expr, files, env, scratch, skips=None:
                        collected.append(py) or {})
    assert rt.build_units(merge, args, envs, ["tests"], {}, tmp_path, [], {}, {},
                          failed) == [] and len(collected) == 2
    # the whole run exits 1 (here with --plan, which collects but runs nothing)
    monkeypatch.setenv(rt.CI_PYTHON_ENV, str(tmp_path / "nowhere"))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(empty))
    assert rt.main(["--tier", "merge", "--plan", "--files", "tests/test_test_tiers.py"]) == 1


def test_a_hosted_phase_with_the_runners_interpreter_runs(tmp_path):
    import argparse

    rt = _runner()
    merge = rt.TIERS["merge"]
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    base = {"PATH": "/usr/bin", "AGENTSPARSE_SITE": str(empty)}
    args = argparse.Namespace(asic_route=False, hide_injector=False, python=sys.executable,
                              chunk_s=None)
    envs = rt.phase_envs(merge, base, tmp_path, args)
    right = _fake_python(tmp_path / "py311", _good_probe(rt))
    pythons, not_run, failed = rt.resolve_hosted(
        merge, {**base, rt.CI_PYTHON_ENV: str(right)}, envs, tmp_path)
    assert pythons == {"hosted": str(right)} and not_run == {} and failed == {}
    assert envs["hosted"]["USER"] == "runner" and envs["hosted"][rt.HIDE_INJECTOR_ENV] == "1"


def test_the_plan_prints_the_not_run_phase(tmp_path, monkeypatch, capsys):
    rt = _runner()
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    monkeypatch.delenv(rt.CI_PYTHON_ENV, raising=False)
    monkeypatch.setenv("AGENTSPARSE_SITE", str(empty))
    assert rt.main(["--tier", "merge", "--plan", "--files", "tests/test_test_tiers.py"]) == 0
    out = capsys.readouterr().out
    assert "  phase hosted: NOT RUN: no Python 3.11 configured" in out


WORKFLOW = Path(".github") / "workflows" / "ci.yml"
JOB_BEGIN, JOB_END = "# BEGIN framework job", "# END framework job"


def _workflow_text(root: Path = ROOT) -> str:
    """The workflow GitHub runs for the framework: the framework job (between its BEGIN and
    END markers) of the repository's root workflow when the framework is a directory of a
    larger repository (the public layout: agentsparse/ beside the template and the
    injector, whose own .github/ GitHub does not run), else the package's own workflow."""
    above = root.parent / WORKFLOW
    if above.is_file():
        text = above.read_text()
        if JOB_BEGIN in text and JOB_END in text:
            return text.split(JOB_BEGIN, 1)[1].split(JOB_END, 1)[0]
    return (root / WORKFLOW).read_text()


def _workflow_pins(root: Path = ROOT) -> tuple[set[str], set[str]]:
    """The Python versions and the pip requirements the framework's workflow names (the
    package itself and the optional injector aside)."""
    import re
    import shlex

    text = _workflow_text(root)
    pythons = set(re.findall(r"python-version:\s*[\"']?([0-9.]+)", text))
    reqs = set()
    for cmd in re.findall(r"pip install ([^\n]+)", text):
        for tok in shlex.split(cmd):
            if not tok.startswith("-") and tok != "." and "://" not in tok:
                reqs.add(tok)
    return pythons, reqs


def test_the_pins_are_read_from_the_workflow_github_runs(tmp_path):
    """In the public repository GitHub runs only the root workflow; the package's own copy
    is inert there, so its pins say nothing about the hosted run."""
    pkg = tmp_path / "repo" / "agentsparse"
    (pkg / WORKFLOW).parent.mkdir(parents=True)
    (pkg / WORKFLOW).write_text('python-version: "3.10"\n- run: pip install old==1\n')
    assert _workflow_pins(pkg) == ({"3.10"}, {"old==1"})  # alone: its own workflow
    (tmp_path / "repo" / WORKFLOW).parent.mkdir(parents=True)
    (tmp_path / "repo" / WORKFLOW).write_text(
        "jobs:\n  " + JOB_BEGIN + '\n  framework:\n      python-version: "3.11"\n'
        '      - run: pip install "numpy>=2" pytest==9\n      - run: pip install -e . '
        "--no-deps\n  " + JOB_END + '\n  other:\n      python-version: "3.12"\n'
        "      - run: pip install torch\n")
    assert _workflow_pins(pkg) == ({"3.11"}, {"numpy>=2", "pytest==9"})


def test_the_workflow_and_the_hosted_phase_agree_on_python_and_pins():
    """One version of each: the gate's hosted phase checks its interpreter against
    HOSTED_PYTHON and HOSTED_PIP; the hosted runner installs what the workflow says."""
    rt = _runner()
    assert _workflow_pins() == ({rt.HOSTED_PYTHON}, set(rt.HOSTED_PIP))
    fresh = (ROOT / "docs" / "testing.md").read_text()
    assert "pip install " + " ".join(f'"{r}"' if ">" in r else r for r in rt.HOSTED_PIP) \
        in fresh  # the fresh-clone recipe
