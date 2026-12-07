"""The replay source: a captured tensor (contract ``bridge.md``) as a stream of ``IN_W``-bit
words, through ``agentsparse.bridge``.

The array is taken in integer form: ``<role>_int`` when the capture carries it, else the
``<role>`` array quantized with the shared specification (``spec``: a ``spec.json``, as
``bridge.quantize`` reads it), else ``<role>`` itself when it is already integer. A
floating-point array without a specification is refused: the hardware sees integers, and
which integers is the specification's decision, not this module's. Elements are taken in
row-major order as two's-complement fields of their dtype's width, packed lane 0 low,
``IN_W / bits`` to a word; the last word is zero-filled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def elements(path: str | Path, role: str = "input", spec: str | Path | None = None
             ) -> tuple[Any, int, str]:
    """``(flat int64 array, element bits, capture name)`` of one role of a capture."""
    import numpy as np

    from agentsparse import bridge

    cap = bridge.load(path)
    arrays = dict(cap.arrays)
    key = f"{role}_int"
    if key not in arrays and spec is not None:
        arrays.update(bridge.quantize(cap.arrays, bridge.load_spec(spec)))
    if key in arrays:
        arr = arrays[key]
    elif role in arrays and np.issubdtype(arrays[role].dtype, np.integer):
        arr = arrays[role]
        key = role
    else:
        raise ValueError(f"capture {cap.name}: no integer {role!r} array; give the shared "
                         f"specification (spec.json) so bridge.quantize can make {key}")
    bits = int(arr.dtype.itemsize * 8)
    return np.asarray(arr, dtype=np.int64).reshape(-1), bits, f"{cap.name}:{key}"


def words(path: str | Path, p: dict[str, Any], role: str = "input",
          spec: str | Path | None = None, limit: int | None = None
          ) -> tuple[list[int], str]:
    """``(IN_W-bit words, workload name)``: the role's elements packed into words, at most
    ``limit`` words."""
    flat, bits, name = elements(path, role, spec)
    if p["IN_W"] % bits:
        raise ValueError(f"IN_W={p['IN_W']} is not a whole number of {bits}-bit elements")
    per = p["IN_W"] // bits
    mask = (1 << bits) - 1
    n_words = -(-len(flat) // per)
    if limit is not None:
        n_words = min(n_words, int(limit))
    out = []
    for k in range(n_words):
        w = 0
        for j, e in enumerate(flat[k * per:(k + 1) * per]):
            w |= (int(e) & mask) << (bits * j)
        out.append(w)
    return out, f"capture:{name}" + (f"[:{n_words}w]" if limit is not None else "")
