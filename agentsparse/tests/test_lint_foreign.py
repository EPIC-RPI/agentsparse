"""Three false reports `asp lint --files` gave on a foreign design (report 35, section 2.7),
each reproduced on a fixture of our own (tests/fixtures/lint/foreign/):

- pkg_order/: packages that name each other, and modules that import a package or name it
  by scope. Each file is linted as its own top; Verilator finds a package through -y too
  late ("before declaration") or not at all (`p::x`), so 34 S11 errors and four skipped
  S13 checks came from file order alone (lint/pkgs.py). A package linted as its own top
  still has Verilator's UNUSEDPARAM for a parameter only its users read (`fp_base_pkg`):
  that one is Verilator's, not an order error.
- ydir/: a module from a `-y` directory; S6 across the hierarchy did not elaborate ("unknown
  module") because slang was not given the directory.
- s14_mask/: a one-hot valid selected by a reset register, `v_q ? (1 << ch_q) : '0`, was
  S14 for the reset-less `ch_q`; three variants where `ch_q` does reach the valid after
  reset must still be reported (lint/xreset.py).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint.pkgs import Packages

FOREIGN = Path(__file__).parent / "fixtures" / "lint" / "foreign"
PKG = FOREIGN / "pkg_order"
needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not installed")
needs_yosys = pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")


def _names(paths: list[Path]) -> list[str]:
    return [p.name for p in paths]


def test_packages_come_before_their_users_in_order():
    pk = Packages(sorted(PKG.glob("*.sv")), [])
    assert _names(pk.before(PKG / "fp_import.sv")) == ["fp_base_pkg.sv", "fp_width_pkg.sv"]
    assert _names(pk.before(PKG / "fp_scoped.sv")) == ["fp_base_pkg.sv", "fp_width_pkg.sv"]
    assert _names(pk.before(PKG / "fp_width_pkg.sv")) == ["fp_base_pkg.sv"]
    assert pk.before(PKG / "fp_base_pkg.sv") == []


def test_a_package_is_found_in_a_search_directory():
    pk = Packages([PKG / "fp_scoped.sv"], [PKG])
    assert _names(pk.before(PKG / "fp_scoped.sv")) == ["fp_base_pkg.sv", "fp_width_pkg.sv"]


def _order_trouble(rep) -> list[str]:
    errors = [f"{v.file}:{v.line}: {v.message}" for v in rep.violations
              if v.rule == "S11" and "Verilator error" in v.message]
    return errors + [n for n in rep.notes if "not checked" in n and "G2-G4" not in n]


@needs_verilator
@pytest.mark.parametrize("reverse", [False, True])
def test_a_package_set_lints_in_any_order(reverse):
    files = sorted(PKG.glob("*.sv"), reverse=reverse)
    rep = lint.lint_files(files)
    assert _order_trouble(rep) == []
    unused = [v for v in rep.violations if v.rule == "S11"]
    assert [(Path(v.file).name, "UNUSEDPARAM" in v.message) for v in unused] == \
        [("fp_base_pkg.sv", True)]


@needs_verilator
def test_packages_from_a_y_directory(tmp_path):
    shutil.copy(PKG / "fp_scoped.sv", tmp_path / "fp_scoped.sv")
    rep = lint.lint_files([tmp_path / "fp_scoped.sv"], include_dirs=[PKG])
    assert _order_trouble(rep) == []
    assert not [v for v in rep.violations if v.file.endswith("fp_scoped.sv")
                and v.rule == "S11"]


VB = FOREIGN / "vendored_below"


def test_a_vendored_package_below_our_own_module_is_given():
    """vb_top -> vb_first (ours) -> lzc (vendored, imports cf_math_pkg): vb_top names no
    package, Verilator still elaborates lzc under it (package SQ3, item 4)."""
    pk = Packages([VB / "vb_top.sv"], [VB])
    assert _names(pk.below(VB / "vb_top.sv")) == ["vb_first.sv"]
    assert "cf_math_pkg.sv" in _names(pk.for_verilator(VB / "vb_top.sv"))


@needs_verilator
@pytest.mark.parametrize("both", [False, True])
def test_a_vendored_cell_below_our_own_module_lints(both):
    files = [VB / "vb_top.sv", *([VB / "vb_first.sv"] if both else [])]
    rep = lint.lint_files(files)
    assert _order_trouble(rep) == []
    # the waiver file follows the vendored cell down: no finding inside third_party/
    assert not [v for v in rep.violations if "third_party" in str(v.file)], rep.violations


@needs_yosys
def test_s6_elaborates_a_module_from_a_y_directory():
    rep = lint.lint_files([FOREIGN / "ydir" / "top"], include_dirs=[FOREIGN / "ydir" / "lib"])
    assert not [n for n in rep.notes if "S6 (hierarchy) not checked" in n], rep.notes
    s6 = [(Path(v.file).name, v.line) for v in rep.violations if v.rule == "S6"]
    assert s6 == [("yd_top.sv", 14)]


def _s14(name: str) -> list[tuple[str, str]]:
    rep = lint.lint_files([FOREIGN / "s14_mask" / f"{name}.sv"])
    assert not [n for n in rep.notes if "not checked" in n and "G2-G4" not in n], rep.notes
    out = []
    for v in rep.violations:
        if v.rule == "S14":
            reg, port = v.message.split("`")[1], v.message.split("`")[3]
            out.append((reg, port))
    return out


@needs_yosys
def test_s14_one_hot_valid_masked_by_a_reset_register_is_clean():
    assert _s14("sm_onehot") == []


@needs_yosys
@pytest.mark.parametrize(("name", "expected"), [
    # v_q resets to 1: the valid is one-hot of an unknown channel after reset (the ready
    # follows it through `fire`)
    ("sm_reset_one", [("ch_q", "in_ready"), ("ch_q", "out_valid")]),
    # ch_q reaches the valid when no request is held
    ("sm_leak", [("ch_q", "out_valid")]),
    # the select is an input, not a reset register
    ("sm_input_sel", [("ch_q", "out_valid")]),
])
def test_s14_still_reports_a_resetless_register_that_reaches_the_valid(name, expected):
    assert sorted(_s14(name)) == expected


@needs_yosys
def test_s14_snippet_with_a_resetless_valid_is_still_reported():
    """b14: the valid register itself has no reset (yosys names it by the output net)."""
    rep = lint.lint_files([Path(__file__).parent / "fixtures" / "lint" / "snippets"
                           / "b14_resetless_ctrl.sv"])
    assert sorted(v.message.split("`")[3] for v in rep.violations if v.rule == "S14") == \
        ["in_ready", "out_valid"]
