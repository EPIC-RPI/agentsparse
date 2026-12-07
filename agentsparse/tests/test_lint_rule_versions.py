"""Rule versions (hardware-style.md 1.4, "Rule versions"): every style rule records the
version it entered and was tightened in, in one table, and a finding under a rule newer
than the study's framework says so (the rule, the version, the reference, the two ways
out) while it still fails the lint."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from agentsparse import cli, lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import rules, versions

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs" / "contracts" / "hardware-style.md"
GOOD = Path(__file__).parent / "fixtures" / "lint" / "good_study"


def test_every_rule_has_a_since_version_in_one_table():
    for r in rules.RULES:
        assert re.fullmatch(r"\d+\.\d+", r.since), r.id
        for v, what in r.tightened:
            assert rules.version_key(v) > rules.version_key(r.since) and what, r.id
    assert set(rules.VERSIONS) <= set(rules.BY_ID)  # no entry for a rule lint does not know
    assert rules.BY_ID["S13"].since == "1.1" and rules.BY_ID["S1"].since == "1.0"
    assert [v for v, _ in rules.BY_ID["S7"].tightened] == ["1.3"]


def test_the_version_constant_is_the_contracts_version_line():
    assert versions.style_version_of(CONTRACT.read_text()) == rules.STYLE_VERSION
    index = (ROOT / "docs" / "contracts" / "README.md").read_text()
    assert f"| `hardware-style.md` | {rules.STYLE_VERSION} |" in index


def test_newer_than_compares_versions_and_reads_old_ones_as_1_0():
    assert rules.newer_than("S7", "1.2") == [rules.VERSIONS["S7"][-1]]
    assert rules.newer_than("S7", "1.3") == []
    assert rules.newer_than("S1", "0.5") == []  # before 1.0 counts as 1.0
    assert [v for v, _ in rules.newer_than("S13", "0.5")] == ["1.1"]
    assert [v for v, _ in rules.newer_than("S9", "1.0")] == ["1.1", "1.3"]


def test_rules_table_prints_the_versions():
    text = rules.table()
    assert "since 1.1" in text and "tightened 1.3:" in text


@pytest.mark.parametrize("layout", ["own repository", "one repository with the others"])
def test_style_version_at_reads_the_contract_at_a_commit(tmp_path, monkeypatch, layout):
    """The framework's own repository, or the public one that holds it as the directory
    agentsparse/ beside the template and the injector: the contract path was read from the
    repository's root, so the version was None there."""
    import subprocess

    repo = tmp_path / "repo"
    pkg = repo if layout == "own repository" else repo / "agentsparse"
    (pkg / "docs" / "contracts").mkdir(parents=True)
    (pkg / "docs" / "contracts" / "hardware-style.md").write_text("# Style\n\nVersion 9.7\n")
    (repo / "agentsparse-hw-template").mkdir()
    (repo / "agentsparse-hw-template" / "README.md").write_text("t\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)
    monkeypatch.setattr(versions, "REPO", pkg)
    assert versions.style_version_at("HEAD") == "9.7"
    assert versions.style_version_at("no-such-commit-xyz") is None
    assert versions.style_version_at("HEAD;rm") is None  # never a command line


def test_style_version_at_reads_this_checkouts_contract():
    got = versions.style_version_at("HEAD")
    if got is None:
        pytest.skip("not a git checkout")
    assert re.fullmatch(r"\d+\.\d+", got)


def _study(tmp_path: Path, pin: str | None) -> Path:
    root = tmp_path / "s"
    shutil.copytree(GOOD, root)
    toml = (root / "study.toml").read_text()
    if pin:
        toml = toml.replace('package    = "0.2"\n', f'package    = "0.2"\nframework  = "{pin}"\n')
    (root / "study.toml").write_text(toml)
    return root


def _with_s10(root: Path) -> None:
    """A finding the old framework would not have made either: S10 at a tiny ceiling."""
    toml = (root / "study.toml").read_text()
    (root / "study.toml").write_text(toml.replace("max_module_statements = 120",
                                                  "max_module_statements = 4"))


@needs_verilator
def test_a_finding_under_a_rule_newer_than_the_pin_says_so(tmp_path, monkeypatch, capsys):
    root = _study(tmp_path, "abc1234")
    _with_s10(root)
    # the pin's contract said 1.2; S10 is pretended tightened in 1.4 for this test
    monkeypatch.setattr(versions, "style_version_at", lambda c: "1.2" if c == "abc1234" else None)
    monkeypatch.setitem(rules.VERSIONS, "S10", (("1.0", "the rule"),
                                                 ("1.4", "statements, not lines")))
    report = lint.lint_study(root, run_tools=False)
    assert not report.ok  # the stop stays: the message explains it, it does not lift it
    assert [e["rule"] for e in report.newer_rules] == ["S10"]
    assert report.reference["kind"] == "pin" and report.reference["style"] == "1.2"
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(root), "lint", "--no-tools"]) == 1
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("newer rule: S10"))
    assert "tightened in style 1.4 (statements, not lines)" in line
    assert 'study.toml [study] framework = "abc1234"' in line and "style 1.2" in line
    assert "fix the RTL" in line and "waive S10 for the file in study.toml [style] waivers" \
        in line
    summary = out.strip().splitlines()[-1]
    assert summary.startswith("lint:") and "under rules newer than the study's pin abc1234" \
        in summary and "(S10 1.4)" in summary


@needs_verilator
def test_no_message_when_the_rule_is_as_old_as_the_pin(tmp_path, monkeypatch):
    root = _study(tmp_path, "abc1234")
    _with_s10(root)
    monkeypatch.setattr(versions, "style_version_at", lambda c: rules.STYLE_VERSION)
    report = lint.lint_study(root, run_tools=False)
    assert not report.ok and report.newer_rules == []  # nothing is newer than the current
    assert "newer" not in report.summary()


@needs_verilator
def test_an_unreadable_pin_is_said_and_names_the_last_tightening(tmp_path, monkeypatch, capsys):
    root = _study(tmp_path, "abc1234")
    _with_s10(root)
    monkeypatch.setattr(versions, "style_version_at", lambda c: None)
    report = lint.lint_study(root, run_tools=False)
    assert report.newer_rules and not report.newer_rules[0]["known"]
    monkeypatch.chdir(tmp_path)
    cli.main(["-C", str(root), "lint", "--no-tools"])
    out = capsys.readouterr().out
    assert "newer rule?: S10" in out and "could not be read" in out


@needs_verilator
def test_an_unpinned_study_is_compared_with_its_last_passing_regression(tmp_path, monkeypatch):
    from agentsparse.flow import framework

    root = _study(tmp_path, None)
    _with_s10(root)
    framework.write_passed(root, "sim_rtl", "default", "0.2.0.dev0+def5678", None, True)
    monkeypatch.setattr(versions, "style_version_at", lambda c: "1.2" if c == "def5678" else None)
    monkeypatch.setitem(rules.VERSIONS, "S10", (("1.0", "the rule"), ("1.4", "statements")))
    report = lint.lint_study(root, run_tools=False)
    assert report.reference["kind"] == "last pass" and report.reference["commit"] == "def5678"
    assert "the study pins none" in versions.lines(report)[0]
    assert "its last passing regression def5678" in report.summary()


@needs_verilator
def test_a_study_with_no_reference_is_told_so_not_stopped_silently(tmp_path, capsys,
                                                                   monkeypatch):
    """No pin and no passing regression with a framework commit (a top-k study's state):
    one line says lint cannot tell whether the rules are newer."""
    from agentsparse.flow import framework

    root = _study(tmp_path, None)
    _with_s10(root)
    framework.write_passed(root, "sim_rtl", "default", "0.2.0.dev0", None, True)  # no commit
    report = lint.lint_study(root, run_tools=False)
    assert not report.ok and report.reference["kind"] == "none"
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(root), "lint", "--no-tools"]) == 1
    out = capsys.readouterr().out
    (line,) = [ln for ln in out.splitlines() if ln.startswith("newer rule?:")]
    assert "no reference version for this study" in line
    assert "S10 (1, last tightened in style 1.4)" in line
    assert "Pin the framework" in line and "re-run asp regress" in line
    assert "cannot date against this study (no reference version)" in out.strip().splitlines()[-1]


@needs_verilator
def test_a_waived_finding_is_not_counted(tmp_path, monkeypatch):
    root = _study(tmp_path, "abc1234")
    toml = (root / "study.toml").read_text().replace(
        "max_module_statements = 120\nwaivers = []",
        'max_module_statements = 4\nwaivers = [{file = "hw/rtl/*.sv", rule = "S10", '
        'reason = "fixture"}]')
    (root / "study.toml").write_text(toml)
    monkeypatch.setattr(versions, "style_version_at", lambda c: "1.2")
    monkeypatch.setitem(rules.VERSIONS, "S10", (("1.0", "the rule"), ("1.4", "statements")))
    report = lint.lint_study(root, run_tools=False)
    assert report.ok and report.newer_rules == []


# Every arrival or tightening of the current style version, with the findings it adds to
# the shipped RTL and the open studies (asp lint before and after, house profile). Fix-
# forward is allowed only while this says "none" everywhere: a change that adds findings to
# an existing study needs the opt-in mode first (rules.OPT_IN_BUILT; hardware-style.md, "Rule
# versions"). Checked 2026-11-26 for 1.4: harness RTL, the topk_matvec unit and
# six studies of the time.
CHANGES_ADD_FINDINGS = {
    ("S10", "1.4"): "none",  # 120 / 200 statements: every module passing 1.3 passes
    ("S17", "1.4"): "none",  # no shipped or open-study RTL imports a package
}


def test_every_rule_change_of_this_version_says_whom_it_adds_findings_to():
    current = {(rid, v) for rid, hist in rules.VERSIONS.items() for v, _ in hist
               if v == rules.STYLE_VERSION}
    assert current == set(CHANGES_ADD_FINDINGS), (
        "list each rule change of this version with the studies it adds findings to")
    adds = {k: v for k, v in CHANGES_ADD_FINDINGS.items() if v != "none"}
    assert not adds or rules.OPT_IN_BUILT, (
        f"{adds} add findings to existing studies: the opt-in mode for "
        "newer rules must be built first")
