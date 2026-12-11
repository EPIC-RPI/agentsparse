"""Descriptor and golden model of hw/rtl/attn_k.sv: the attention unit at the decode
kernel's boundary (study dk-attn). ``op_spa`` (brought in unchanged from
an earlier attention study of this project, golden ``model/op_spa.py::golden``) between two thin adapter
modules, so that every input frame gives exactly one output frame (the decode kernel's
error rule, its contract 3.9 as revised in K1):

- ``ak_gtap`` passes the input frames to ``op_spa`` and, at each frame's last beat, pushes a
  flag: 1 when ``op_spa`` writes no output frame for it (``g = 0``, or a frame of one beat,
  whose descriptor reads as ``g = 0``: ``op_spa``'s contract section 5);
- ``ak_fill`` writes, per flag in order, either ``op_spa``'s next output frame (to its
  ``out_last``) or, for a flagged frame, one zero beat with ``last``.

Every other frame's words are ``op_spa``'s: ``attend_frame``'s ``out_words`` for a frame in
the unit's domain, zero words (``den = 0``) for a refused one. The ports are the operator
slot's, so ``asp export rtl attn_k --wrap tapa`` gives the kernel's streams S22 (``in``),
S23 (``req``), S24 (``rsp``) and S27 (``out``) and the end-of-call word.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import op_spa
from config import PARAMS

BEAT = op_spa.BEAT
G_BYTE = PARAMS["AK_G_BYTE"]

SIGNATURE: dict[str, Any] = {**op_spa.SIGNATURE, "unit": "attn_k", "golden": "attn_k:golden"}
PORTS = op_spa.PORTS
CSR = op_spa.CSR
FRAME = op_spa.FRAME
cfg_user = op_spa.cfg_user
workload = op_spa.workload


def gtap_flags(frames: Sequence[bytes]) -> list[int]:
    """ak_gtap: per input frame (its bytes as whole beats) the flag it pushes, 1 when the
    frame has fewer than two beats or its descriptor's ``g`` byte is 0."""
    out = []
    for f in frames:
        beats = -(-len(f) // BEAT)
        out.append(int(beats < 2 or f[G_BYTE] == 0))
    return out


def fill_stream(unit_frames: Sequence[bytes], flags: Sequence[int]) -> list[bytes]:
    """ak_fill: the output frames, per flag in order: the unit's next frame (flag 0) or one
    zero beat (flag 1). (The negative control nc-no-fill, ``AK_FILL = 0``, plants an RTL
    that drops the zero beat; this function stays the requirement it must fail.)"""
    it = iter(unit_frames)
    out = []
    for fl in flags:
        if fl:
            out.append(bytes(BEAT))
        else:
            out.append(next(it))
    rest = list(it)
    if rest:
        raise ValueError(f"{len(rest)} unit frames left over: the flags and the unit's "
                         "frames disagree")
    return out


def golden(x: np.ndarray, kv_image: np.ndarray, **params: Any) -> np.ndarray:
    """Output rows of the boundary unit for input rows ``x``: ``op_spa.golden`` row by row,
    and one zero beat for a row ``op_spa`` answers with no words."""
    rows = [bytes(np.asarray(r, dtype=np.uint8)) for r in np.asarray(x, dtype=np.uint8)]
    unit = [bytes(op_spa.golden(np.frombuffer(r, dtype=np.uint8)[None], kv_image, **params)[0])
            for r in rows]
    flags = gtap_flags(rows)
    out = fill_stream([u for u, f in zip(unit, flags, strict=True) if not f], flags)
    if len({len(o) for o in out}) > 1:
        raise ValueError("rows of one call have one length (one g per call)")
    return np.stack([np.frombuffer(o, dtype=np.uint8) for o in out]) if out else \
        np.zeros((0, BEAT), dtype=np.uint8)


__all__ = ["CSR", "FRAME", "PORTS", "SIGNATURE", "cfg_user", "fill_stream", "golden",
           "gtap_flags", "workload"]
