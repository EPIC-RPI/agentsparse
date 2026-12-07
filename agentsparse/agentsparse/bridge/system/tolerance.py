"""Block error and the comparison rule of each arithmetic class (``docs/system-check.md``,
"Tolerance").

=============  ==========================================================================
class          rule
=============  ==========================================================================
``exact``      equal
``quantiser``  equal, except ties (a code off by one at an element within ``eps_code`` of
               a rounding boundary; :mod:`.ties`)
``fp-basic``   bit-equal (``ulp = 0``), or within a declared ulp bound
``fp-library`` the block error at most ``block_rel``, after at most ``max_tie_flips`` tie
               codes are removed
=============  ==========================================================================

The **block error** of a probe instance with kernel value ``c`` and emulator value ``e`` is
``max|c - e| / max(max|e|, tiny)``: relative to the block's largest magnitude, so an
element near zero does not dominate. The L2-relative error and the ulp distance of the
worst element are reported beside it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .manifest import Tolerance

TINY = float(np.finfo(np.float32).tiny)


def _ordered(a: np.ndarray) -> np.ndarray:
    """float32 bits mapped to integers that order like the floats (for ulp distances)."""
    i = np.ascontiguousarray(a, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def ulp_distance(c: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Per element, how many float32 values lie between ``c`` and ``e``."""
    return np.abs(_ordered(c) - _ordered(e))


def block_error(c: np.ndarray, e: np.ndarray) -> dict[str, Any]:
    """``inf_rel`` (the block error), ``l2_rel``, the worst element's flat ``index`` and
    its ``ulp`` distance, and ``equal`` (bit-equal)."""
    c = np.asarray(c, dtype=np.float32).reshape(-1)
    e = np.asarray(e, dtype=np.float32).reshape(-1)
    equal = bool(c.tobytes() == e.tobytes())
    d = np.abs(c.astype(np.float64) - e.astype(np.float64))
    scale = max(float(np.max(np.abs(e))) if e.size else 0.0, TINY)
    worst = int(np.argmax(d)) if d.size else 0
    l2 = float(np.linalg.norm(d) / max(float(np.linalg.norm(e.astype(np.float64))), TINY))
    return {"inf_rel": 0.0 if equal else float(d[worst] / scale), "l2_rel": 0.0 if equal
            else l2, "index": worst, "ulp": int(ulp_distance(c, e).max()) if d.size else 0,
            "equal": equal}


def holds(cls: str, err: dict[str, Any], tol: Tolerance) -> bool:
    """Whether a float or exact probe's error meets its class rule."""
    if err["equal"]:
        return True
    if cls == "fp-basic":
        return err["ulp"] <= tol.ulp
    if cls == "fp-library":
        return err["inf_rel"] <= tol.block_rel
    return False  # exact (and quantiser codes, which go through ties)


def rule_text(cls: str, tol: Tolerance) -> str:
    return {"exact": "equal", "quantiser": "equal except ties",
            "fp-basic": f"within {tol.ulp} ulp", "fp-library":
            f"block error at most {tol.block_rel:g} after at most {tol.max_tie_flips} tie "
            "codes"}[cls]


__all__ = ["TINY", "block_error", "holds", "rule_text", "ulp_distance"]
