"""Parameters of the lower-OR multiplier study: the only place a parameter is defined.

The reviewed modules hw/rtl/mul_or_bw.sv and hw/rtl/mul_or_sm.sv take their parameter
defaults from hw/rtl/gen/params.svh, which the package renders from PARAMS. The cells the
replay harness runs (cells/gen/, one per variant) are generated copies of those modules
with the variant's K and C written in (model/or_cells.py); the sweep over variants is
defined there.

Override for one run: `asp regress --set K=6 --set CORR=1` (the C values follow).
"""

from __future__ import annotations

import sys
from pathlib import Path

PARAMS: dict[str, int] = {
    "W": 8,  # operand bits (two's complement); products are 2*W bits
    "K": 4,  # low partial-product columns reduced by OR instead of adders (0: exact)
    "CORR": 1,  # 1: add the correction constant when both operands are non-zero
    "C_BW": 3,  # derived: correction constant of mul_or_bw at K (0 when CORR = 0)
    "C_SM": 3,  # derived: correction constant of mul_or_sm at K (0 when CORR = 0)
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """The correction constants follow from W, K and CORR (model/approx_mul.py)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from approx_mul import correction

    on = bool(p["CORR"])
    return {"C_BW": correction("bw", p["K"], p["W"]) if on else 0,
            "C_SM": correction("sm", p["K"], p["W"]) if on else 0}


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
