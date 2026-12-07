"""Cell library: contract, twins, drift check, characterisation, twin-vs-RTL check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.cells.model import add_loa4, mul_trunc6, mul_udm

FIX = Path(__file__).parent / "fixtures" / "replay" / "cells"
SIM_OK, SIM_WHY = rtlcheck.sim_available()
needs_sim = pytest.mark.skipif(not SIM_OK, reason=SIM_WHY or "simulator absent")


def test_library_has_the_contract_minimum():
    have = set(cells.names())
    assert {"mul_exact", "mul_trunc6", "mul_udm", "add_exact", "add_loa4"} <= have
    approx_mul = [n for n in have if cells.load(n).op == "mul"
                  and cells.load(n).cls == "approximate"]
    assert len(approx_mul) >= 2


@pytest.mark.parametrize("name", cells.names())
def test_library_cells_have_no_drift(name):
    assert cells.check(name) == []
    c = cells.load(name)
    assert c.source and c.description
    assert cells.load(c.baseline).cls == "exact"


def test_drift_check_finds_every_disagreement():
    problems = " | ".join(cells.check(FIX / "drift_cell.toml"))
    assert "declares modules ['drift_cellx']" in problems
    assert "OUT_W" in problems and "sidecar y = 10" in problems
    assert "latency 1 but the module has no clk" in problems
    assert "twin NAME is 'drift_cell_old'" in problems


def test_unknown_cell_names_the_library():
    with pytest.raises(cells.CellError, match="mul_exact"):
        cells.load("no_such_cell")


def test_twins_refuse_values_outside_the_port():
    with pytest.raises(ValueError, match="signed 8-bit"):
        cells.load("mul_exact").numerical(np.array([128]), np.array([1]))


def test_trunc_twin_is_the_array_and_its_closed_form():
    a, b = cells.all_pairs(cells.load("mul_trunc6"))
    assert (mul_trunc6.numerical(a, b, t=0) == a * b).all()  # nothing dropped: exact
    assert (mul_trunc6.numerical(a, b) == a * b - mul_trunc6.dropped(a, b)).all()
    # by hand: 127 * 127 = 16129; low 7 bits all ones, so every one of the 21 bits in
    # columns 0..5 is dropped: sum over k < 6 of (k + 1) * 2^k = 321
    assert int(mul_trunc6.numerical(127, 127)) == 16129 - 321


def test_udm_block_and_composition():
    x, z = np.meshgrid(np.arange(4), np.arange(4))
    blk = mul_udm.udm2(x, z)
    assert blk[3, 3] == 7 and (blk[x * z != 9] == (x * z)[x * z != 9]).all()
    assert int(mul_udm.numerical(3, 3)) == 7
    assert int(mul_udm.numerical(-3, 3)) == -7
    # 15 = digits (3, 3): every one of the four block products is 3 * 3 -> 7
    assert int(mul_udm.numerical(15, 15)) == 7 + 7 * 4 * 2 + 7 * 16
    assert int(mul_udm.numerical(-128, -128)) == 16384  # magnitude 128: exact


def test_loa_by_hand():
    # 7 + 9: low nibble 0111 | 1001 = 1111, carry-in 0 & 1 = 0, high 0 + 0 -> 15
    assert int(add_loa4.numerical(7, 9)) == 15
    # 8 + 8: low 1000 | 1000 = 1000, carry-in 1, high 0 + 0 + 1 -> 16 + 8 = 24
    assert int(add_loa4.numerical(8, 8)) == 24
    assert int(add_loa4.numerical(-128, -128)) == -256  # the growth bit holds it


def test_characterize_exact_cells_have_no_error():
    for name in ("mul_exact", "add_exact", "mul_exact_p2"):
        rep = cells.characterize(name)
        assert rep["exhaustive"] and rep["vectors"] == 65536
        assert rep["error_rate"] == rep["med"] == rep["wce"] == rep["bias"] == 0


def test_characterize_trunc_matches_the_expected_drop():
    rep = cells.characterize("mul_trunc6")
    # uniform inputs: each of the 21 dropped bits a_i & b_j is one with probability 1/4
    expected = sum(2 ** (i + j) for i in range(7) for j in range(7) if i + j < 6) / 4
    assert rep["bias"] == pytest.approx(-expected) and rep["med"] == pytest.approx(expected)
    assert rep["wce"] == 321


def test_characterize_samples_above_8x8():
    rep = cells.characterize(FIX / "wide_mul.toml", samples=20000, seed=1)
    assert not rep["exhaustive"] and rep["vectors"] == 20000 and rep["seed"] == 1
    assert 0 < rep["wce"] <= 15 and rep["bias"] < 0


def test_product_table_is_the_twin():
    t = cells.product_table("mul_udm")
    assert t.shape == (256, 256)
    assert t[3 + 128, 3 + 128] == 7 and t[-5 + 128, 7 + 128] == int(mul_udm.numerical(-5, 7))


@needs_sim
@pytest.mark.parametrize("name", ["mul_trunc6", "mul_exact_p2"])
def test_twin_matches_rtl_on_every_pair(name, tmp_path):
    v = cells.rtl_check(name, tmp_path)
    assert v["ok"], v.get("log_tail")
    assert v["summary"]["vectors"] == 65536 and v["summary"]["mismatches"] == 0


@needs_sim
def test_rtl_check_catches_a_wrong_twin(tmp_path):
    v = cells.rtl_check(FIX / "bad_trunc.toml", tmp_path)
    assert v["ok"] is False
    assert v["summary"]["mismatches"] == int(np.count_nonzero(
        mul_trunc6.dropped(*cells.all_pairs(cells.load("mul_trunc6")))))


def test_rtl_check_skips_without_a_simulator(monkeypatch, tmp_path):
    monkeypatch.setattr(rtlcheck, "sim_available", lambda: (False, "verilator not found"))
    assert cells.rtl_check("mul_exact", tmp_path) == {"ok": None,
                                                     "skipped": "verilator not found"}


# -- cells re-derived from earlier same-author cells and from published designs -----------

from agentsparse.harness.cells import catalogue  # noqa: E402
from agentsparse.harness.cells.model import (  # noqa: E402
    add_seg,
    add_trunc,
    mul_bam,
    mul_cmp42,
    mul_mitchell,
)

NEW_CELLS = ("add_trunc", "add_seg", "mul_bam", "mul_mitchell", "mul_cmp42")


def test_new_cells_state_provenance_and_licence():
    for name in NEW_CELLS:
        c = cells.load(name)
        assert c.cls == "approximate" and c.references
        if name.startswith("add_"):
            assert "earlier Apache-2.0 cell by the same author" in c.source
        else:
            assert "Not derived from the earlier same-author cells" in c.source


def test_exact_corners_of_the_parameterised_cells():
    a, b = cells.all_pairs(cells.load("add_trunc"))
    assert (add_trunc.numerical(a, b, K=0) == a + b).all()
    assert (add_seg.numerical(a, b, S=8) == a + b).all()  # one segment: no cut
    assert (mul_bam.numerical(a, b, V=0, H=0) == a * b).all()
    assert (mul_cmp42.numerical(a, b, K=0) == a * b).all()
    assert (mul_cmp42.numerical(a, b, K=3) == a * b).all()  # columns 0..2 hold < 4 bits


def test_trunc_and_seg_adders_by_hand():
    # 7 + 9 with K = 2: 4 + 8 = 12; -1 + -1 with K = 4: -16 + -16 = -32
    assert int(add_trunc.numerical(7, 9, K=2)) == 12
    assert int(add_trunc.numerical(-1, -1, K=4)) == -32
    rep = cells.characterize(cells.load("add_trunc", {"K": 4}))
    assert rep["wce"] == 30 and rep["bias"] == -15  # each operand loses 0..15, uniform
    # S = 4: 15 + 1 = 16 but the carry out of bits 3..0 is dropped -> 0
    assert int(add_seg.numerical(15, 1)) == 0
    assert int(add_seg.numerical(-128, -128)) == -256  # the top segment is exact
    # S = 2: cuts at 2, 4, 6 -> worst case drops 4 + 16 + 64
    assert cells.characterize(cells.load("add_seg", {"S": 2}))["wce"] == 84
    assert add_seg.top_lsb(3) == 6 and add_seg.top_lsb(1) == 7 and add_seg.top_lsb(8) == 0


def test_seg_adder_errs_only_by_dropped_carries():
    a, b = cells.all_pairs(cells.load("add_seg"))
    err = a + b - add_seg.numerical(a, b, S=2)
    # every error is a sum of distinct carry weights 2^2, 2^4, 2^6
    assert set(np.unique(err)) <= {sum(w for i, w in enumerate((4, 16, 64)) if m >> i & 1)
                                   for m in range(8)}


def test_bam_keeps_the_stated_partial_products():
    # 3 * 3 = bits (0,0) (1,0) (0,1) (1,1); H = 2 drops rows 0 and 1 entirely
    assert int(mul_bam.numerical(3, 3, V=0, H=2)) == 0
    # V = 2 drops columns 0 and 1: (0,0)=1, (1,0)=2, (0,1)=2 -> 9 - 5 = 4
    assert int(mul_bam.numerical(-3, 3, V=2, H=0)) == -4
    a, b = cells.all_pairs(cells.load("mul_bam"))
    y = mul_bam.numerical(a, b)
    assert (np.abs(y) <= np.abs(a * b)).all() and (np.sign(y) * np.sign(a * b) >= 0).all()


def test_mitchell_is_the_two_case_formula_and_its_bound():
    a, b = cells.all_pairs(cells.load("mul_mitchell"))
    y = mul_mitchell.numerical(a, b)
    assert (y == mul_mitchell.closed_form(a, b)).all()
    exact = a * b
    nz = exact != 0
    rel = np.abs(exact - y)[nz] / np.abs(exact[nz])
    assert (np.abs(y) <= np.abs(exact)).all() and rel.max() == pytest.approx(1 / 9)
    for p in (1, 2, 4, 64, -128):  # exact when one operand is a power of two
        assert int(mul_mitchell.numerical(p, -3)) == -3 * p
    # 3 * 3: logs 1.5 + 1.5 = 3.0 (carry into the characteristic) -> 2^3 = 8
    assert int(mul_mitchell.numerical(3, 3)) == 8


# Table III of Momeni et al. (author's version): (x4, x3, x2, x1) -> (carry', sum')
MOMENI_TABLE_III = {
    (0, 0, 0, 0): (0, 1), (0, 0, 0, 1): (0, 1), (0, 0, 1, 0): (0, 1), (0, 0, 1, 1): (0, 1),
    (0, 1, 0, 0): (0, 1), (0, 1, 0, 1): (1, 0), (0, 1, 1, 0): (1, 0), (0, 1, 1, 1): (1, 1),
    (1, 0, 0, 0): (0, 1), (1, 0, 0, 1): (1, 0), (1, 0, 1, 0): (1, 0), (1, 0, 1, 1): (1, 1),
    (1, 1, 0, 0): (0, 1), (1, 1, 0, 1): (1, 1), (1, 1, 1, 0): (1, 1), (1, 1, 1, 1): (1, 1),
}


def test_compressor_is_momeni_design_2_table_iii():
    wrong = 0
    for (x4, x3, x2, x1), want in MOMENI_TABLE_III.items():
        carry, s = mul_cmp42.cmp42(*(np.array(v) for v in (x1, x2, x3, x4)))
        assert (int(carry), int(s)) == want
        wrong += 2 * int(carry) + int(s) != x1 + x2 + x3 + x4
    assert wrong == 4  # "4 incorrect outputs out of 16"


def test_cmp42_layout_and_the_zero_operand_pitfall():
    # columns 0..6 hold 1..7 bits, column 7 holds 8: groups of four only from column 3
    assert [mul_cmp42.groups(c, 15) for c in range(15)] == \
        [0, 0, 0, 1, 1, 1, 1, 2, 1, 1, 1, 1, 0, 0, 0]
    # an all-zero group still outputs sum' = 1: 0 * x is not 0 once K >= 4
    assert int(mul_cmp42.numerical(0, 0, K=4)) == 8
    assert int(mul_cmp42.numerical(0, 0, K=6)) == 8 + 16 + 32
    assert cells.characterize(cells.load("mul_cmp42", {"K": 4}))["zero_exact_errors"] == 511


def test_parameters_reach_the_twin_and_are_checked():
    c = cells.load("mul_bam", {"V": 8, "H": 0})
    assert c.point == {"V": 8, "H": 0} and c.label == "mul_bam[V=8,H=0]"
    a, b = cells.all_pairs(c)
    assert (c.numerical(a, b) == mul_bam.numerical(a, b, V=8, H=0)).all()
    with pytest.raises(ValueError, match="K = 9"):
        add_trunc.numerical(1, 1, K=9)
    with pytest.raises(ValueError, match="S = 0"):
        add_seg.numerical(1, 1, S=0)


def test_catalogue_rows_and_costs_from_records():
    rs = catalogue.rows([])
    labels = [r["label"] for r in rs]
    assert set(cells.names()) <= {r["cell"] for r in rs}
    assert "mul_bam[V=8,H=2]" in labels and "add_trunc[K=2]" in labels
    assert all(r["exhaustive"] and r["cost"] is None for r in rs)
    rec = {"link": "cost", "tier": "synth_fpga", "ok": True, "unit": "mul_bam",
           "ts": "2026-11-20T10:00:00-0500",
           "params": {"SCOPE": "cell", "OP": "mul", "W": 8, "V": 8, "H": 2, "clk_mhz": 300},
           "metrics": {"lut": {"value": 50, "unit": "count"}, "ff": {"value": 32,
                                                                     "unit": "count"}}}
    older = {**rec, "ts": "2026-11-19T10:00:00-0500",
             "metrics": {"lut": {"value": 99, "unit": "count"}}}
    rs = catalogue.rows([older, rec, {**rec, "ok": False, "ts": "2026-11-21T00:00:00-0500"}])
    got = {r["label"]: r["cost"] for r in rs}
    assert got["mul_bam[V=8,H=2]"]["lut"] == 50 and got["mul_bam[V=8,H=2]"]["clk_mhz"] == 300
    assert got["mul_bam[V=6,H=2]"] is None
    md = catalogue.table(rs, markdown=True)
    assert md.splitlines()[0].startswith("| cell | class | op | params") and "| 50 |" in md


def test_catalogue_grid_covers_every_point():
    args = catalogue.grid_args("add")
    assert args[:1] == ["--cell"] and "add_trunc" in args and "K=2,4,6" in args
    assert "S=2,4" in args


def test_catalogue_cli_runs(capsys):
    from agentsparse.harness.cells.__main__ import main

    assert main(["--markdown"]) == 0
    assert "| mul_mitchell | approximate | mul |" in capsys.readouterr().out


@needs_sim
@pytest.mark.parametrize("name, point", [
    ("add_trunc", {"K": 6}), ("add_seg", {"S": 3}), ("mul_bam", {"V": 8, "H": 2}),
    ("mul_mitchell", {}), ("mul_cmp42", {"K": 8})])
def test_new_twins_match_rtl_on_every_pair(name, point, tmp_path):
    v = cells.rtl_check(cells.load(name, point), tmp_path)
    assert v["ok"], v.get("log_tail")
    assert v["summary"]["vectors"] == 65536 and v["summary"]["mismatches"] == 0
