"""The kernel's online Hadamard transform ``had`` (kernel contract 6.1, A2), taken from the
kernel emulator's source and run on this study's vendored float helpers.

``model/vendor/dk_emu.py`` is the kernel study's ``model/dk_emu.py`` at ``SOURCE_COMMIT``,
whole and unchanged (``study.toml`` ``[[depends]] kernel``: the golden step checks its
digest against the pin). It is never imported as a module (it binds the kernel's own
package); ``had_inv`` and ``had`` are cut out of it by name and run with ``F`` the
vendored ``dkv_fp`` (``model/test_dk_vendor.py`` checks that ``dk_fp``'s definitions this
study copied are unchanged at the kernel's HEAD).

``had_order`` restates the same arithmetic with the stage order as a parameter: ``order =
0`` is the kernel's (step 1 first) and must equal ``had`` (``model/test_dk_elem.py``);
``order = 1`` (step ``n/2`` first: the same matrix, other roundings) is the planted
negative control ``DEFECT = 5``, the kernel study's ``had_reverse``.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import dkv_fp as F
import numpy as np

f32 = np.float32
SOURCE_STUDY = "decode-kernel"
SOURCE_COMMIT = "dc8bcf105fe03baeb70f47c2965645ab655534f5"
SOURCE_FILE = "model/dk_emu.py"
SOURCE_SHA256 = "b224a61b87698039bc0f5d1b3888c5d9e4f43551f70044e574b2168a16fbc308"
VENDORED = Path(__file__).resolve().parent / "vendor" / "dk_emu.py"
COPIED = ["had_inv", "had"]


def _cut() -> dict:
    """``had_inv`` and ``had`` of the vendored file, executed with this study's ``F``."""
    tree = ast.parse(VENDORED.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in COPIED]
    ns = {"np": np, "math": math, "F": F, "f32": f32}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(VENDORED), "exec"), ns)  # noqa: S102
    return ns


_NS = _cut()
had_inv = _NS["had_inv"]
had = _NS["had"]


def had_order(x: np.ndarray, order: int = 0) -> np.ndarray:
    """``had`` with the stage order as a parameter: butterfly stages ``(a, b) -> (ftz(a + b),
    ftz(a - b))`` on the pairs ``(i, i + step)``, ``step = 1, 2, ..., n/2`` (``order = 0``)
    or ``n/2, ..., 1`` (``order = 1``), then ``ftz(y * had_inv(n))``. A non-finite result
    raises ``F.NonFinite`` (status 3)."""
    x = np.asarray(x, dtype=f32)
    n = len(x)
    inv = had_inv(n)
    steps = [1 << b for b in range(n.bit_length() - 1)]
    for step in (steps if order == 0 else steps[::-1]):
        y = x.reshape(n // (2 * step), 2, step)
        a, b = y[:, 0, :], y[:, 1, :]
        x = np.stack([F.ftz(a + b), F.ftz(a - b)], axis=1).reshape(n)
    return F.ftz(x * inv)
