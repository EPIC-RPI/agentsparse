"""How a host array is laid out in card memory for an operator unit (docs/contracts/harness.md,
"operator", operand ``layout``), and back.

Two layouts, both "rows of whole beats":

- ``row``: the array in C order, each row (the last axis) padded with zeros to whole
  beats. A stream or an output ``[frames, n]`` is therefore one frame per row; a 1-D
  array is one row.
- ``column``: column-major for a 2-D ``[n_out, n_in]`` array: column ``j`` (``w[:, j]``)
  is one row of the transposed array, padded to whole beats (one weight column per
  ``n_out`` bytes when ``n_out`` bytes are whole beats, as in section 4).

:func:`pack_into` writes into a caller's buffer (a mapped card buffer: one copy, no Python
bytes); :func:`unpack` reads a buffer back into a new array.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LAYOUTS = ("row", "column")


def _rows(shape: tuple[int, ...], layout: str) -> tuple[int, int]:
    """(rows, elements per row) of an array of ``shape`` in ``layout``."""
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; one of {LAYOUTS}")
    if layout == "column":
        if len(shape) != 2:
            raise ValueError(f"layout 'column' needs a 2-D array, got shape {shape}")
        return shape[1], shape[0]
    if not shape:
        return 1, 1
    return math.prod(shape[:-1]), shape[-1]


def row_bytes(shape: tuple[int, ...], dtype: Any, layout: str, beat_bytes: int) -> int:
    """Bytes of one row in card memory (padded to whole beats)."""
    _, per = _rows(tuple(shape), layout)
    raw = per * np.dtype(dtype).itemsize
    return -(-raw // beat_bytes) * beat_bytes


def nbytes(shape: tuple[int, ...], dtype: Any, layout: str, beat_bytes: int) -> int:
    """Bytes the array takes in card memory."""
    rows, _ = _rows(tuple(shape), layout)
    return rows * row_bytes(shape, dtype, layout, beat_bytes)


def pack_into(dst: np.ndarray, array: np.ndarray, layout: str, beat_bytes: int) -> int:
    """Write ``array`` in ``layout`` into the uint8 buffer ``dst``; returns the bytes
    written. Row padding is zeroed."""
    a = np.asarray(array)
    rows, per = _rows(a.shape, layout)
    rb = row_bytes(a.shape, a.dtype, layout, beat_bytes)
    n = rows * rb
    if dst.size < n:
        raise ValueError(f"buffer of {dst.size} bytes cannot hold {n}")
    src = a.T if layout == "column" else a
    raw = per * a.dtype.itemsize
    if raw == rb:  # no padding: one copy through a typed view of the buffer
        view = dst[:n].view(a.dtype.newbyteorder("<")).reshape(src.shape)
        np.copyto(view, src, casting="equiv")
    else:
        view = dst[:n].reshape(rows, rb)
        typed = view[:, :raw].view(a.dtype.newbyteorder("<"))
        np.copyto(typed, src.reshape(rows, per), casting="equiv")
        view[:, raw:] = 0
    return n


def to_bytes(array: np.ndarray, layout: str, beat_bytes: int) -> bytes:
    a = np.asarray(array)
    buf = np.empty(nbytes(a.shape, a.dtype, layout, beat_bytes), dtype=np.uint8)
    pack_into(buf, a, layout, beat_bytes)
    return buf.tobytes()


def unpack(src: np.ndarray | bytes, shape: tuple[int, ...], dtype: Any, layout: str,
           beat_bytes: int) -> np.ndarray:
    """The array of ``shape``/``dtype`` stored in ``layout`` at the start of ``src``."""
    buf = np.frombuffer(src, dtype=np.uint8) if isinstance(src, bytes | bytearray) else src
    dt = np.dtype(dtype).newbyteorder("<")
    rows, per = _rows(tuple(shape), layout)
    rb = row_bytes(shape, dt, layout, beat_bytes)
    raw = per * dt.itemsize
    block = buf[:rows * rb].reshape(rows, rb)[:, :raw]
    vals = np.ascontiguousarray(block).view(dt).reshape(rows, per)
    if layout == "column":
        return np.ascontiguousarray(vals.T.reshape(shape)).astype(np.dtype(dtype))
    return vals.reshape(shape).astype(np.dtype(dtype))
