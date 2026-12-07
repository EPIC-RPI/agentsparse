"""S3's clocked-block forms, written to hardware-style v1.3: a clocked block loads named
values (signals, constants, slices, concatenations, shifts by a constant, a word of
storage at a named address, a counter's step by a constant) under chains of named
conditions, one assignment per register per path. Each form has a fixture that lints
clean under S3 and a fixture of its nearest rejected neighbours
(tests/fixtures/lint/s3_forms/); every line lint must flag carries a ``// S3`` (or
``// S9``) marker, so the expectation is read from the fixture itself.

The memory fixtures hold at most 1,024 bits of storage, which v1.3 S9 lets the using
module keep (v1.2 called every write by index an inferred memory); the S9 rules above
that size are pinned by tests/test_lint_style13.py."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint.rules import BY_ID

FORMS = Path(__file__).parent / "fixtures" / "lint" / "s3_forms"
pytestmark = pytest.mark.skipif(tool_path("verilator") is None, reason="verilator not installed")
CASES = sorted(p.stem for p in FORMS.glob("*.sv"))


def marked(path: Path, rule: str) -> list[int]:
    return [i for i, text in enumerate(path.read_text().splitlines(), 1)
            if re.search(rf"//.*\b{rule}\b", text) and not text.lstrip().startswith("//")]


def found(path: Path, rule: str) -> list[int]:
    report = lint.lint_files([path], run_tools=False)
    return sorted(v.line for v in report.violations if v.rule == rule)


def test_every_form_has_an_accepted_and_a_rejected_fixture():
    expected = [f"s3_{form}_{kind}" for form in ("counter", "memory", "moves")
                for kind in ("ok", "rej")]
    assert expected == CASES


@pytest.mark.parametrize("name", CASES)
def test_s3_and_s9_lines_are_the_marked_ones(name):
    path = FORMS / f"{name}.sv"
    for rule in ("S3", "S9"):
        assert found(path, rule) == marked(path, rule), rule
    if name.endswith("_ok"):
        assert marked(path, "S3") == []
    else:
        assert len(marked(path, "S3")) >= 3


def test_the_rule_text_names_the_forms():
    text = BY_ID["S3"].checks
    for words in ("named", "counter step", "word of storage",
                  "one assignment per register per path"):
        assert words in text, words
