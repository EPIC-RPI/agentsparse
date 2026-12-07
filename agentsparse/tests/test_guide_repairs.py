"""``asp next`` repairs after an outside review: the framework-pin step says
what ``results.append`` will do, the module plan is read by its backticked names (a
removed module or a prose bullet no longer holds back every evidence step), the
template's whole worked example is found in both flavors, and citations in verdict.md
are matched in one pass over the text."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from test_guide import SIM_OK, SV, _git, add, make_study

from agentsparse import cli, guide, results
from agentsparse.dossier import docs
from agentsparse.guide.state import planned_modules


def cited_in(rows, text):  # looked up when called: the unfixed module has no such name
    from agentsparse.guide import state

    return state.cited_in(rows, text)

PIN_STEP = "The installed framework is not the one this study pins"


def _commit(root: Path, msg: str) -> None:
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", msg)


def _pinned_study(tmp_path: Path, mode: str | None) -> Path:
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)  # written before the pin
    toml = (root / "study.toml").read_text().replace(
        'package = "0.2"\n', 'package = "0.2"\nframework = "0000000"\n'
        + (f'framework_pin = "{mode}"\n' if mode else ""))
    (root / "study.toml").write_text(toml)
    _git(root, "add", "-A")
    _commit(root, "pin")
    return root


def _appends(root: Path) -> bool:
    """Whether results.append takes a record in this study now (the behaviour the step
    must describe), judged by the record writer itself."""
    rec = results.record(root, link="function", tier="sim_rtl", metrics=SIM_OK,
                         tools={"t": "1"}, params={"W": 8, "N": 4}, role="candidate",
                         unit="tiny_top")
    try:
        results.append(root, rec)
    except results.RecordError:
        return False
    return True


@pytest.mark.parametrize("mode", [None, "refuse", "warn"])
def test_pin_step_says_what_append_does(tmp_path, mode):
    root = _pinned_study(tmp_path, mode)
    step = next(s for s in guide.steps(guide.read(root, lint=False)) if s.title == PIN_STEP)
    kept = _appends(root)
    assert kept == (mode == "warn")  # the writer's behaviour, independent of asp next
    if kept:
        assert "Records are kept, marked off the pin" in step.why
        assert "Records are refused" not in step.why
    else:
        assert "Records are refused until they agree." in step.why
        assert "Records are kept" not in step.why


def test_pin_step_runs_the_interpreter_asp_runs_on(tmp_path):
    root = _pinned_study(tmp_path, None)
    step = next(s for s in guide.steps(guide.read(root, lint=False)) if s.title == PIN_STEP)
    run = step.commands[-1]
    assert sys.executable in run and " python -m" not in run


PLAN = """# c

Status: draft

## 7. Module plan
- `spa_front`: takes a frame; golden `model/x.py::front`.
- spa_mac (added; removed later, module plan change): it was the products.
- note: the library cells are named per module.
- ~~`spa_old`~~: struck out.
- `spa_out`: packs the output; golden `model/x.py::out`.

> - spa_query (phase 1): quoted plan of an earlier phase.
"""


def test_module_plan_with_backticks_reads_only_backticked_bullets(tmp_path):
    path = tmp_path / "c.md"
    path.write_text(PLAN)
    assert planned_modules(docs.read(path)) == ["spa_front", "spa_out"]


def test_module_plan_without_backticks_is_read_by_first_word(tmp_path):
    path = tmp_path / "c.md"
    path.write_text("# c\n\n## 7. Module plan\n- abs_mag: magnitude\n- keep_filter: stage\n")
    assert planned_modules(docs.read(path)) == ["abs_mag", "keep_filter"]


def test_removed_module_bullet_no_longer_hides_the_evidence_steps(tmp_path):
    """A paged-attention study's case: a removed module kept in the plan without backticks
    made asp next ask for it and drop every evidence step, stale records included."""
    root = make_study(tmp_path)
    contract = (root / "contract.md").read_text().replace(
        "- `tiny_top`: the adder; golden `model/tiny.py::add`\n",
        "- `tiny_top`: the adder; golden `model/tiny.py::add`\n"
        "- tiny_old (removed 2026-11-23, module plan change): it was a register stage.\n")
    (root / "contract.md").write_text(contract)
    _commit(root, "plan")
    add(root, "function", "sim_rtl", SIM_OK)
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _commit(root, "change")
    found = guide.steps(guide.read(root, lint=False))
    assert not any("tiny_old" in s.title for s in found)
    assert any("stale" in s.title for s in found)


# --- the template's worked example ------------------------------------------------------


def _template() -> Path:
    tpl = Path(__file__).resolve().parents[2] / "agentsparse-hw-template"
    if (tpl / "template.toml").is_file():
        return tpl
    from agentsparse.flow.new import NewError, template_dir

    try:
        return template_dir(None)
    except NewError as exc:
        pytest.skip(f"no study template: {exc}")


EXAMPLE_PLAN = "- `add_one`: adds one; golden `model/add.py::add_one`\n"


def _fresh(tmp_path: Path, flavor: str, monkeypatch) -> Path:
    for k, v in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"),
                 ("GIT_COMMITTER_NAME", "t"), ("GIT_COMMITTER_EMAIL", "t@t")):
        monkeypatch.setenv(k, v)
    root = tmp_path / f"fresh-{flavor}"
    assert cli.main(["new", str(root), "--flavor", flavor, "--template",
                     str(_template())]) == 0
    tiny = make_study(tmp_path / "src", hardware=False, git=False)
    (root / "brief.md").write_text((tiny / "brief.md").read_text())
    contract = (tiny / "contract.md").read_text().replace(
        "- `tiny_top`: the adder; golden `model/tiny.py::add`\n", EXAMPLE_PLAN)
    (root / "contract.md").write_text(contract)
    subprocess.run(["git", "-C", str(root), "commit", "-qam", "brief and contract"],
                   check=True, capture_output=True)
    return root


def _example_files(root: Path) -> set[str]:
    """Every file `asp new` put under hw/, model/ and tb/ but what is the study's own
    from the start: its parameters, the generated headers, the HLS directives."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "hw", "model", "tb"],
                         check=True, capture_output=True, text=True).stdout.split()
    return {p for p in out if p != "model/config.py" and "/gen/" not in p
            and not p.endswith("directives.tcl")}


@pytest.mark.parametrize("flavor", ["rtl", "hls"])
def test_git_rm_of_a_fresh_study_removes_the_whole_example(tmp_path, monkeypatch, flavor):
    root = _fresh(tmp_path, flavor, monkeypatch)
    expected = _example_files(root)
    assert expected  # the template has an example to remove
    found = guide.steps(guide.read(root, lint=False))
    step = next(s for s in found if s.title == "Replace the template's worked example")
    (cmd,) = step.commands
    assert cmd.startswith("git rm -r ")
    args = cmd.removeprefix("git rm -r ").split()
    covered = {f for f in expected for a in args if f == a or f.startswith(a + "/")}
    assert covered == expected, sorted(expected - covered)
    # the example's own modules and stages are not "outside the plan"
    assert not any(s.title.startswith("Module(s) outside") for s in found), [
        s.title for s in found]
    # and once it is gone, asp next no longer asks for it
    subprocess.run(["git", "-C", str(root), *cmd.split()[1:]], check=True,
                   capture_output=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "rm"], check=True,
                   capture_output=True)
    state = guide.read(root, lint=False)
    assert not [p for p in state.worked_example if not p.startswith("study.toml")]


def test_property_file_stays_with_an_adopted_module(tmp_path, monkeypatch):
    root = _fresh(tmp_path, "rtl", monkeypatch)
    contract = (root / "contract.md").read_text().replace(
        EXAMPLE_PLAN, EXAMPLE_PLAN + "- `keep_filter`: kept from the template\n")
    (root / "contract.md").write_text(contract)
    found = guide.read(root, lint=False).worked_example
    assert "hw/rtl/keep_filter.sv" not in found
    assert "hw/fv/keep_filter_props.sv" not in found
    assert "hw/fv/kept_counter_props.sv" in found


def test_property_file_stays_with_an_edited_module(tmp_path, monkeypatch):
    """Not planned, but changed: the module is the study's now, and so is its property
    file (a git rm of the file alone would leave asp prove without it)."""
    root = _fresh(tmp_path, "rtl", monkeypatch)
    rtl = root / "hw" / "rtl" / "kept_counter.sv"
    rtl.write_text(rtl.read_text() + "// adopted\n")
    found = guide.read(root, lint=False).worked_example
    assert "hw/rtl/kept_counter.sv" not in found
    assert "hw/fv/kept_counter_props.sv" not in found
    assert "hw/fv/keep_filter_props.sv" in found


# --- citations in verdict.md ------------------------------------------------------------


def test_cited_in_matches_full_ids_and_lone_suffixes():
    rows = [{"id": "20261121T135026-e01e00"}, {"id": "20261121T135026-abc123"},
            {"id": "20261121T135026-0f0f0f"}, {"id": "20261121T135026-777777"}]
    text = ("Q1 rests on 20261121T135026-e01e00 and on abc123; the hash 30f0f0f0 holds "
            "the third id's digits inside a longer run: no citation.")
    assert [r["id"][-6:] for r in cited_in(rows, text)] == ["e01e00", "abc123"]
    assert cited_in(rows, "") == []


class _Scans:
    """Stands in for ``re`` (or a compiled pattern) and counts the calls that scan a
    string of at least ``big`` characters: the verdict's text, not an id."""

    def __init__(self, inner, big: int, counter: list[int]) -> None:
        self._inner, self._big, self._n = inner, big, counter

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name not in ("search", "match", "fullmatch", "findall", "finditer", "sub",
                        "subn", "split") or not callable(attr):
            return attr

        def scan(*args, **kwargs):
            if any(isinstance(a, str) and len(a) >= self._big for a in args):
                self._n[0] += 1
            return attr(*args, **kwargs)
        return scan


def test_verdict_citations_are_read_in_one_pass_on_a_large_study(tmp_path, monkeypatch):
    """The framework facts of asp next (which framework the records verdict.md cites ran
    on) took 41 s of 91 on a paged-attention study's 24,957 records: a regex search of the
    whole verdict per record. Counted, not timed: the scans of the text must not grow
    with the records."""
    import re

    from agentsparse import study as study_mod
    from agentsparse.guide import state as state_mod

    root = make_study(tmp_path)
    cited_ids = set(range(0, 2_000, 7))
    text = " ".join(f"see {i:06x} and 2026{i:08x}" for i in sorted(cited_ids)) * 3
    (root / "verdict.md").write_text(text)
    rows = [{"id": f"20261121T135026-{i:06x}", "ok": True,
             "source": {"package": f"0.2.0.dev0+{'ab12cd3' if i % 2 else 'ef45ab6'}"}}
            for i in range(2_000)]
    st = study_mod.load(root)
    state = state_mod.State(root=root, study=st)
    scans = [0]
    monkeypatch.setattr(state_mod, "re", _Scans(re, len(text) // 2, scans))
    if hasattr(state_mod, "_HEX_RUN"):
        monkeypatch.setattr(state_mod, "_HEX_RUN",
                            _Scans(state_mod._HEX_RUN, len(text) // 2, scans))
    state_mod._framework(state, st, rows)
    assert state.framework_cited == "verdict.md"
    spread = state.framework_spread["commits"]
    assert sum(len(v) for v in spread.values()) == len(cited_ids)
    assert scans[0] <= 3, f"{scans[0]} scans of verdict.md for {len(rows)} records"


def test_library_cells_in_the_module_plan_are_present_not_modules_to_write(tmp_path):
    """Found in use (2026-11-27): the study-contract skill asks the plan to name the library
    cells a module uses; asp next read `asp_mac_lanes` there as a module to write ("module
    plan 0/16 present", "Write module ...") and held back every evidence step."""
    from test_guide import make_study

    from agentsparse import guide
    from agentsparse.guide import advice

    root = make_study(tmp_path)
    contract = root / "contract.md"
    contract.write_text(contract.read_text().replace(
        "- `tiny_top`: the adder; golden `model/tiny.py::add`\n",
        "- `tiny_top`: the adder; golden `model/tiny.py::add`\n"
        "- `asp_fifo` (library, `DEPTH = 4`): the output queue; golden the library's\n"
        "- `asp_ram_sdp` (library): the buffer; golden the library's\n"))
    state = guide.read(root, lint=False)
    assert state.planned_modules == ["tiny_top", "asp_fifo", "asp_ram_sdp"]
    found = guide.steps(state)
    assert not any(s.title.startswith("Write module") for s in found)
    state.lint_ok = True  # the summary line's hardware row (lint itself not run here)
    text = advice.render(state, found, limit=50)
    assert "module plan 3/3 present (2 of them library cells)" in text
    # a module the study must write is still asked for
    contract.write_text(contract.read_text().replace("- `asp_fifo`", "- `tiny_queue`"))
    found = guide.steps(guide.read(root, lint=False))
    assert any(s.title == "Write module tiny_queue (golden function first)" for s in found)
