"""Golden model of the slot's write port (``rtl/op_wr_adapter.sv``) and the rules a unit's
writes obey, shared by every model of the memory behind it: the unit bench's
:class:`~agentsparse.harness.operator.tb.common.WritePort`, the kernel simulations'
memories (``fastsim/harness.cpp`` ``Memory::store``, ``memory_path/sim/env.py``
``AxiMemory``) and the golden image a writing unit's descriptor gives.

- A **burst** is a request ``(addr, beats)``: ``addr`` beat-aligned, 1..``MAX_BURST``
  beats, never across a ``PAGE_BYTES`` page (:func:`check_burst`); it becomes one AXI INCR
  burst ``(addr, beats - 1)`` (AWLEN) with AWID 0.
- Its **beats** follow in request order; beat k of a burst is written at ``addr + k *
  BEAT_BYTES`` with its byte enables (``strb`` bit i: byte i written; a unit without
  ``wr_dstrb`` writes every byte), :func:`store`.
- ``wr_pending`` counts bursts requested and not yet acknowledged, at most
  ``WR_MAX_PEND`` (``model/config.py``, ``op_wr_params.svh``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from . import config


def check_burst(addr: int, beats: int, p: dict[str, Any] | None = None) -> None:
    """Raise ``ValueError`` for a write burst the slot's rules forbid."""
    p = p or config.params()
    bb, page = p["BEAT_BYTES"], p["PAGE_BYTES"]
    if not 1 <= beats <= p["MAX_BURST"]:
        raise ValueError(f"write burst of {beats} beats (1..{p['MAX_BURST']})")
    if addr % bb:
        raise ValueError(f"write burst at {addr:#x}: not beat-aligned")
    if addr % page + beats * bb > page:
        raise ValueError(f"write burst {addr:#x}+{beats} beats crosses a {page}-byte page")


def store(old: bytes, data: bytes, strb: int) -> bytes:
    """One beat after a write of ``data`` with byte enables ``strb`` over ``old``."""
    if len(old) != len(data):
        raise ValueError("a beat's old and new bytes differ in length")
    full = (1 << len(data)) - 1
    if strb & full == full:
        return bytes(data)
    return bytes(d if strb >> i & 1 else o for i, (o, d) in enumerate(zip(old, data,
                                                                            strict=True)))


def write_bursts(requests: Iterable[tuple[int, int]],
                 beats: Iterable[tuple[int, int] | int],
                 p: dict[str, Any] | None = None) -> dict[str, Any]:
    """The adapter's behaviour for a unit's ``requests`` (``(addr, beats)``, in order) and
    data ``beats`` (``(data, strb)`` or bare ``data`` with every byte enabled, integers
    little-endian over ``BEAT_BYTES`` bytes, in order): the AXI bursts ``aw`` (``(addr,
    awlen)``), the W beats ``w`` (``(addr, data, strb, wlast)``, the address each beat
    lands at) and the writes as ``{beat address: (data, strb)}`` in order (``writes``,
    a list). Raises ``ValueError`` for a request the rules forbid or beats that do not
    match the requests."""
    p = p or config.params()
    bb = p["BEAT_BYTES"]
    full = (1 << bb) - 1
    reqs = [(int(a), int(n)) for a, n in requests]
    data = [(int(b), full) if isinstance(b, int) else (int(b[0]), int(b[1])) for b in beats]
    aw, w = [], []
    k = 0
    for a, n in reqs:
        check_burst(a, n, p)
        aw.append((a, n - 1))
        for j in range(n):
            if k >= len(data):
                raise ValueError(f"burst {a:#x}+{n}: {j} of its beats given")
            d, s = data[k]
            w.append((a + j * bb, d, s & full, j == n - 1))
            k += 1
    if k != len(data):
        raise ValueError(f"{len(data) - k} beats beyond the requested bursts")
    return {"aw": aw, "w": w, "writes": [(a, d, s) for a, d, s, _ in w]}


def apply(image: np.ndarray, base: int, writes: Iterable[tuple[int, int, int]],
          beat_bytes: int | None = None) -> np.ndarray:
    """``image`` (uint8, its first byte at address ``base``) after ``writes`` (``(addr,
    data, strb)`` as :func:`write_bursts` gives them); returns a new array."""
    bb = beat_bytes or config.params()["BEAT_BYTES"]
    out = np.asarray(image, dtype=np.uint8).reshape(-1).copy()
    for a, d, s in writes:
        off = a - base
        if off < 0 or off + bb > out.size:
            raise ValueError(f"write at {a:#x} outside the image [{base:#x}, "
                             f"{base + out.size:#x})")
        new = store(out[off:off + bb].tobytes(), int(d).to_bytes(bb, "little"), s)
        out[off:off + bb] = np.frombuffer(new, dtype=np.uint8)
    return out
