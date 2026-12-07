"""The parameterised cells (cells/param/) against the per-variant cells (cells/gen/).

Three checks, so the accuracy path can move to the parameterised cells while the cost
records stay those of the generated files:

- twins: ``mul_or_<form>_kc(a, b, K=k, CORR=c)`` equals the generated twin of the same
  variant on all 65,536 operand pairs, for every generated variant (and CORR = 1 at K <= 2,
  where the constant is 0, equals the uncorrected cell);
- RTL text: below the parameter list each cell is the reviewed module hw/rtl/mul_or_<form>.sv
  token for token, apart from the module name and the one localparam C;
- the C table written in the RTL equals the twin's (model/approx_mul.py::correction).

The RTL of each parameterised cell is checked against its twin on all pairs by
``asp replay run --through sim`` (sim_rtl records); with the generated cells' own sim_rtl
records that closes the chain RTL(param) = twin(param) = twin(gen) = RTL(gen).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in (ROOT / "model", ROOT / "cells" / "param"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import or_cells  # noqa: E402
import or_kc  # noqa: E402
from approx_mul import all_pairs  # noqa: E402

A, B = all_pairs(8)
TWINS = {"sm": or_kc.mul_or_sm_kc, "bw": or_kc.mul_or_bw_kc}


@pytest.mark.parametrize("v", or_cells.VARIANTS, ids=lambda v: v["name"])
def test_twin_equals_generated_cell(v):
    corr = 1 if v["c"] else 0
    want = getattr(or_cells, v["name"])(A, B)
    got = TWINS[v["form"]](A, B, K=v["k"], CORR=corr)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("form", ("sm", "bw"))
@pytest.mark.parametrize("k", (0, 2))
def test_corr_is_a_no_op_where_the_constant_is_zero(form, k):
    np.testing.assert_array_equal(TWINS[form](A, B, K=k, CORR=1), TWINS[form](A, B, K=k, CORR=0))


@pytest.mark.parametrize("form", ("sm", "bw"))
def test_twin_refuses_points_outside_the_table(form):
    with pytest.raises(ValueError):
        TWINS[form](A[:4], B[:4], K=9, CORR=0)


def _tokens(text: str) -> list[str]:
    text = re.sub(r"//[^\n]*", "", text)
    return re.findall(r"\w+|[^\s\w]", text)


@pytest.mark.parametrize("form", ("sm", "bw"))
def test_rtl_is_the_reviewed_module(form):
    reviewed = (ROOT / "hw" / "rtl" / f"mul_or_{form}.sv").read_text()
    cell = (ROOT / "cells" / "param" / f"mul_or_{form}_kc.sv").read_text()
    body_r = reviewed.split("\n) (\n", 1)[1]  # from the port list on
    body_c = cell.split("\n) (\n", 1)[1]
    body_c = re.sub(r"\n  localparam int C = .*?;\n", "\n", body_c, flags=re.DOTALL)
    body_r = body_r.replace(f"endmodule : mul_or_{form}", "endmodule : X")
    body_c = body_c.replace(f"endmodule : mul_or_{form}_kc", "endmodule : X")
    assert _tokens(body_c) == _tokens(body_r)


@pytest.mark.parametrize("form", ("sm", "bw"))
def test_rtl_constant_table_is_the_golden_one(form):
    cell = (ROOT / "cells" / "param" / f"mul_or_{form}_kc.sv").read_text()
    pairs = {int(k): int(c) for k, c in re.findall(r"\(K == (\d)\) \? (\d+)", cell)}
    table = or_kc.C_TABLE[form]
    assert pairs == {k: table[k] for k in range(3, 9)}
    assert table[0] == table[1] == table[2] == 0  # the cell's fall-through value
