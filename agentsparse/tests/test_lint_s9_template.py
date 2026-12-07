"""S9 (d) under hardware-style 1.4: a memory module
may also hold a read-valid flag, an output (pipeline) register after the read, or both;
nothing else. Fixtures in tests/fixtures/lint/s9_template/: ``*_pass`` hold 32,768 bits in
the template with the allowed extras (no S9), ``*_flag`` one thing more (S9 naming it)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path

pytestmark = pytest.mark.skipif(tool_path("verilator") is None,
                                reason="verilator not found (lint reads its tree)")
FIX = Path(__file__).parent / "fixtures" / "lint" / "s9_template"


def _s9(name: str) -> list:
    report = lint.lint_files([FIX / f"{name}.sv"], run_tools=False)
    return [v for v in report.violations if v.rule == "S9"]


@pytest.mark.parametrize("name", ["tpl_valid_pass", "tpl_outreg_pass", "tpl_both_pass"])
def test_the_template_with_a_read_valid_flag_or_an_output_register(name):
    assert _s9(name) == [], [v.format() for v in _s9(name)]


def test_a_second_output_register_after_one_read_is_something_else():
    (v,) = _s9("tpl_second_out_flag")
    assert "also loads `rd_out2_q`" in v.message and "an output register" in v.message


def test_only_a_read_valid_flag_may_be_reset():
    (v,) = _s9("tpl_reset_data_flag")
    assert "has a reset of `rd_out_q`" in v.message and "read-valid flag" in v.message


def test_a_flag_from_the_write_enable_is_no_read_valid_flag():
    (v,) = _s9("tpl_flag_other_flag")
    assert "also loads `wr_seen_q`" in v.message
