"""Twins of the parameterised lower-OR cells (cells/param/mul_or_<form>_kc.sv).

``numerical(a, b, K=..., CORR=...)`` per form, as the replay harness and the injector call a
cell with settable parameters (harness.md 0.3): the golden functions of model/approx_mul.py
at that K, with C = ``correction(form, K)`` when CORR = 1 and 0 otherwise. The table of C is
computed from the golden model once, for K = 0..8 at W = 8, and is the one the cells write
as a localparam; any other point is refused rather than silently given another constant.

Imported as ``or_kc:mul_or_sm_kc`` with the study's model/ and this directory on the path
(the twin-import convention), so ``approx_mul`` is the study's golden model.
"""

from __future__ import annotations

import numpy as np
from approx_mul import FORMS, W_DEFAULT, correction

W_A, W_B, W_Y = 8, 8, 16  # widths of both cells (the drift check reads these)
K_RANGE = range(0, 9)  # the K values the cells' C table covers
C_TABLE = {form: tuple(correction(form, k, W_DEFAULT) for k in K_RANGE) for form in FORMS}


def constant(form: str, K: int, CORR: int) -> int:  # noqa: N803 (the cell's parameter names)
    """The correction constant the cell adds at (K, CORR)."""
    if int(K) not in K_RANGE or int(CORR) not in (0, 1):
        raise ValueError(f"mul_or_{form}_kc: K must be 0..8 and CORR 0 or 1, got K={K}, "
                         f"CORR={CORR}")
    return C_TABLE[form][int(K)] if int(CORR) else 0


def mul_or_sm_kc(a: np.ndarray, b: np.ndarray, K: int = 4, CORR: int = 0  # noqa: N803
                 ) -> np.ndarray:
    """Twin of mul_or_sm_kc: model/approx_mul.py::mul_or_sm at K, C(K, CORR)."""
    return FORMS["sm"](a, b, int(K), constant("sm", K, CORR), W_A)


def mul_or_bw_kc(a: np.ndarray, b: np.ndarray, K: int = 4, CORR: int = 0  # noqa: N803
                 ) -> np.ndarray:
    """Twin of mul_or_bw_kc: model/approx_mul.py::mul_or_bw at K, C(K, CORR)."""
    return FORMS["bw"](a, b, int(K), constant("bw", K, CORR), W_A)
