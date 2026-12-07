"""Two run directories of the same plan compared byte for byte (``docs/system-check.md``,
"Two bitstreams"): for two builds of a design whose logic after reset is meant to be equal
(a relink with another floorplan or reset tree, a new mode run at an old mode's settings).
Every probe, the prompt state and every guarded region's read-back must be byte-equal;
the first difference is named by probe and index.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .manifest import Manifest
from .rundir import RunDir


def _first(a: np.ndarray, b: np.ndarray) -> list[int] | None:
    """``[]`` when byte-equal, the index of the first differing element, or ``None`` when
    the dtype or shape differs."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return None
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.tobytes() == b.tobytes():
        return []
    if a.ndim == 0:
        return [0]
    ab = a.reshape(-1).view(np.uint8).reshape(a.size, a.itemsize)
    bb = b.reshape(-1).view(np.uint8).reshape(b.size, b.itemsize)
    flat = int(np.flatnonzero((ab != bb).any(axis=1))[0])
    return [int(x) for x in np.unravel_index(flat, a.shape)]


def compare(manifest: Manifest, a: RunDir, b: RunDir) -> dict[str, Any]:
    """``probes_compared``, ``probes_equal``, ``differences`` (probe, index) and
    ``bit_exact``."""
    diffs: list[dict[str, Any]] = []
    names = sorted(set(a.doc.get("probes") or {}) | set(b.doc.get("probes") or {}))
    compared = equal = 0
    for name in names:
        compared += 1
        if not (a.has(name) and b.has(name)):
            diffs.append({"probe": name, "index": None, "why": "present in one run only"})
            continue
        x, y = a.probe(name), b.probe(name)
        idx = _first(x, y)
        if idx == []:
            equal += 1
        elif idx is None:
            diffs.append({"probe": name, "index": None, "why": f"{x.dtype} {list(x.shape)} "
                          f"against {y.dtype} {list(y.shape)}"})
        else:
            diffs.append({"probe": name, "index": idx, "why": "bytes differ"})
    if a.doc["prompt_state"]["sha256"] != b.doc["prompt_state"]["sha256"]:
        diffs.append({"probe": "prompt_state", "index": None, "why": "another prompt state"})
    for g in manifest.guards:
        compared += 1
        x, y = a.guard_after(g.region), b.guard_after(g.region)
        if x is None or y is None:
            diffs.append({"probe": f"guard {g.region}", "index": None,
                          "why": "no read-back in one run"})
        elif _first(x, y) == []:
            equal += 1
        else:
            diffs.append({"probe": f"guard {g.region}", "index": _first(x, y),
                          "why": "bytes differ"})
    return {"probes_compared": compared, "probes_equal": equal, "differences": diffs,
            "bit_exact": not diffs and compared > 0,
            "steps": [a.steps, b.steps]}


__all__ = ["compare"]
