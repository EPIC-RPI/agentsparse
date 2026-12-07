"""Bytes-and-requests model of SparQ's KV-cache reads under candidate cache layouts.

The FPGA side of the co-design (Alveo U280, HBM) measured that SparQ's step 1 —
reading ``r`` of ``d`` channels of *every* cached key — is bandwidth-inefficient
when K is stored row-major: every row becomes its own short request and the
per-request cost dominates (1.5× slower than reading everything). A second,
channel-major copy of K makes the same read 2.8× faster than dense, at the price
of storing K twice. This module is the arithmetic behind the alternatives: for a
configuration ``(n, d, g, groups, b, k_blocks)`` and a layout it returns, per
decode token and per KV head, the **bytes**, **requests** and **beats per
request** of each pass, and (labelled as an estimate) the time those imply
under a request-efficiency curve anchored on the silicon measurements.

Vocabulary (the hardware's): ``g`` = channels per contiguous channel group,
``groups`` = channel groups read in step 1 (``r = g · groups``), ``b`` =
positions per block, ``k_blocks`` = blocks read in step 2 (``k = b · k_blocks``),
``n`` = cached positions, ``d`` = head dim, ``elem_bytes`` = cache element size
(int8 on the hardware). Memory: 64-byte beats; one request per contiguous run,
runs longer than ``max_burst_beats`` beats are split.

Layouts:

- ``0`` **row-major** K (and V). Step 1 touches every row: one request per row
  covering the beats that hold the selected channels (``step1_beats_per_row``:
  worst case ``min(groups, beats per row)``, the realized mean is what the
  policy measures). Step 2 reads the selected blocks: one request per block of
  ``b`` contiguous rows, for K and for V.
- ``1`` **tiled copy** (``KT``): K stored twice — row-major *and* channel-major
  (all ``n`` positions of a channel group contiguous). Step 1 streams ``groups``
  long runs from ``KT``; step 2 reads blocks from row-major K as in layout 0.
  Costs 2× K capacity and, per token, ``d/g`` extra partial-beat writes.
- ``2`` **single tiled layout, channel-group-major tiles**: K stored once as
  tiles of ``b`` rows × ``g`` channels, ordered ``[channel group][block]``. Step 1
  is the same long run per channel group as layout 1; step 2 reads ``d/g``
  tiles (``b·g·elem_bytes`` bytes each, strided) per selected block. No
  duplication; the cache writer lands each new row in ``d/g`` tiles.
- ``3`` **single tiled layout, block-major tiles**: tiles ordered
  ``[block][channel group]`` — step 2 reads one contiguous ``b·d`` run per
  block, step 1 reads one ``b·g`` tile per (group, block).

- ``4`` **split**: for a *static* channel set (a calibrated permutation with
  ``groups`` fixed groups — the finding, ``docs/decisions.md`` 2026-09-07, that one
  calibrated group of 32 channels per (layer, KV head) scores like dynamic selection): the ``r``
  selected channels of K are stored channel-major (one contiguous run of
  ``n·r`` bytes, streamed by step 1) and the other ``d − r`` channels row-major.
  Step 2 reads two pieces per block (``b·r`` and ``b·(d − r)`` bytes). One copy;
  the writer lands each row in two pieces. Step 1 needs no runtime selection.

V is row-major in every layout (step 2 reads whole V rows of the selected
blocks; nothing in SparQ reads V by channel).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

LAYOUT_NAMES = {
    0: "row-major",
    1: "tiled copy (KT)",
    2: "tiled (group-major)",
    3: "tiled (block-major)",
    4: "split (static channels)",
}
PASSES = ("step1_k", "step2_k", "step2_v")
BEAT_BYTES = 64


def _ceil_div(a: float, b: float) -> int:
    return int(math.ceil(a / b)) if b else 0


def _runs(bytes_: float, beat_bytes: int, max_burst_beats: int) -> int:
    """Requests needed for one contiguous run of ``bytes_`` bytes."""
    return _ceil_div(_ceil_div(bytes_, beat_bytes), max_burst_beats) if bytes_ > 0 else 0


def access_pattern(
    layout: int,
    *,
    n: int,
    d: int = 128,
    g: int = 1,
    groups: int | None = None,
    r: int | None = None,
    b: int = 1,
    k_blocks: int | None = None,
    k: int | None = None,
    tile_rows: int | None = None,
    elem_bytes: int = 1,
    beat_bytes: int = BEAT_BYTES,
    max_burst_beats: int = 64,
    step1_beats_per_row: float | None = None,
    step1_fraction: float = 1.0,
    dense: bool = False,
) -> dict[str, Any]:
    """Beats/bytes, requests and beats per request per pass for one decode token and one
    KV head. Bytes are beat-granular (what the memory transfers).

    ``groups``/``r`` and ``k_blocks``/``k`` are alternative spellings
    (``r = g·groups``, ``k = b·k_blocks``). ``tile_rows`` is the storage tile height of
    layouts 2/3 (default ``b``; must be a multiple of ``b``): a selection block smaller
    than the tile is read as ``d/g`` strided pieces. ``step1_beats_per_row`` overrides
    the row-major step-1 beats touched per row (default: worst case).
    ``step1_fraction`` scales step 1 (temporal reuse of the position set recomputes it
    every ``T`` tokens: pass ``1/T``). ``dense=True`` models the no-selection read.
    Returns a dict with a ``passes`` block (per pass: ``bytes``, ``requests``, ``beats``,
    ``beats_per_request``), totals, per-position bytes, the per-token write cost of the
    layout and its K capacity factor.
    """
    if layout not in LAYOUT_NAMES:
        raise ValueError(f"layout must be one of {sorted(LAYOUT_NAMES)}, got {layout}")
    if d % g:
        raise ValueError(f"g={g} must divide d={d}")
    tile = tile_rows or b
    if tile % b:
        raise ValueError(f"tile_rows={tile} must be a multiple of b={b}")
    groups = groups if groups is not None else (r // g if r is not None else d // g)
    k_blocks = k_blocks if k_blocks is not None else (k // b if k is not None else _ceil_div(n, b))
    k_blocks = min(k_blocks, _ceil_div(n, b))
    row_bytes = d * elem_bytes
    beats_per_row = _ceil_div(row_bytes, beat_bytes)
    blocks = k_blocks
    p: dict[str, dict[str, float]] = {}

    def beats(bytes_: float) -> int:
        return _ceil_div(bytes_, beat_bytes)

    if dense:
        stream = beats(n * row_bytes)
        p["step1_k"] = {"beats": 0, "requests": 0}
        p["step2_k"] = {"beats": stream, "requests": _ceil_div(stream, max_burst_beats)}
        p["step2_v"] = {"beats": stream, "requests": _ceil_div(stream, max_burst_beats)}
        write = {"requests": 2, "beats": 2 * beats_per_row}
        copies = 1
    else:
        if layout == 0:
            bpr = (
                step1_beats_per_row
                if step1_beats_per_row is not None
                else min(groups, beats_per_row)
            )
            p["step1_k"] = {"beats": n * bpr, "requests": n}
        elif layout in (1, 2):
            run = beats(n * g * elem_bytes)
            p["step1_k"] = {
                "beats": groups * run,
                "requests": groups * _ceil_div(run, max_burst_beats),
            }
        elif layout == 3:  # block-major tiles, one tile piece per (group, tile)
            pieces = _ceil_div(n, tile)
            p["step1_k"] = {
                "beats": groups * pieces * beats(tile * g * elem_bytes),
                "requests": groups * pieces,
            }
        else:  # 4: the static channel set is one channel-major run
            run = beats(n * g * groups * elem_bytes)
            p["step1_k"] = {"beats": run, "requests": _ceil_div(run, max_burst_beats)}
        for key in ("beats", "requests"):
            p["step1_k"][key] *= step1_fraction
        row_major = blocks * beats(b * row_bytes)
        if layout in (0, 1) or (layout == 3 and tile == b):
            p["step2_k"] = {"beats": row_major, "requests": blocks}
        elif layout == 4:  # the selected channels' piece and the rest of the row
            rsel = g * groups
            p["step2_k"] = {
                "beats": blocks
                * (beats(b * rsel * elem_bytes) + beats(b * (d - rsel) * elem_bytes)),
                "requests": 2 * blocks,
            }
        else:  # d/g strided pieces of b·g bytes per block
            p["step2_k"] = {
                "beats": blocks * (d // g) * beats(b * g * elem_bytes),
                "requests": blocks * (d // g),
            }
        p["step2_v"] = {"beats": row_major, "requests": blocks}
        if layout == 0:
            write = {"requests": 2, "beats": 2 * beats_per_row}
        elif layout == 1:
            write = {"requests": 2 + d // g, "beats": 2 * beats_per_row + d // g}
        elif layout == 4:
            write = {"requests": 3, "beats": beats_per_row + 2}
        else:
            write = {"requests": 1 + d // g, "beats": beats_per_row + d // g}
        copies = 2 if layout == 1 else 1

    for entry in p.values():
        entry["bytes"] = entry["beats"] * beat_bytes
        entry["beats_per_request"] = (
            entry["beats"] / entry["requests"] if entry["requests"] else 0.0
        )
    total_bytes = sum(e["bytes"] for e in p.values())
    total_requests = sum(e["requests"] for e in p.values())
    return {
        "layout": layout,
        "layout_name": LAYOUT_NAMES[layout],
        "n": n,
        "d": d,
        "g": g,
        "groups": groups,
        "b": b,
        "k_blocks": k_blocks,
        "tile_rows": tile,
        "r": g * groups,
        "k": b * k_blocks,
        "elem_bytes": elem_bytes,
        "dense": dense,
        "passes": p,
        "bytes": total_bytes,
        "requests": total_requests,
        "beats_per_request": total_bytes / beat_bytes / total_requests if total_requests else 0.0,
        "bytes_per_position": total_bytes / n,
        "write_per_token": write,
        "k_copies": copies,
    }


# --------------------------------------------------------------------------- time estimate
@dataclass
class HBMModel:
    """Request-efficiency model of one HBM pseudo-channel, anchored on silicon.

    ``efficiency(beats_per_request)`` interpolates ``curve`` linearly in
    ``log2(beats/request)`` and holds the end values outside it. The default
    curve is the one the hardware side summarised from its measurements
    (≈ 55 % at one beat per request, ≈ 99 % at 8+); ``fixed_us`` is the
    per-call overhead fitted so the dense anchor is reproduced. Everything this
    class returns is an **estimate**; the anchors in ``ANCHORS_US`` are the
    measurements it is checked against.
    """

    peak_gbps: float = 14.4
    curve: list[tuple[float, float]] = field(default_factory=lambda: [(1.0, 0.55), (8.0, 0.99)])
    fixed_us: float = 0.0
    beat_bytes: int = BEAT_BYTES
    label: str = "estimate"

    def efficiency(self, beats_per_request: float) -> float:
        x = math.log2(max(beats_per_request, 1e-9))
        pts = sorted((math.log2(bp), e) for bp, e in self.curve)
        if x <= pts[0][0]:
            return pts[0][1]
        if x >= pts[-1][0]:
            return pts[-1][1]
        for (x0, e0), (x1, e1) in zip(pts, pts[1:], strict=False):
            if x0 <= x <= x1:
                return e0 + (e1 - e0) * (x - x0) / (x1 - x0)
        return pts[-1][1]  # pragma: no cover

    def pass_us(self, bytes_: float, beats_per_request: float) -> float:
        if bytes_ <= 0:
            return 0.0
        return bytes_ / (self.peak_gbps * 1e3 * self.efficiency(beats_per_request))

    def time_us(self, pattern: dict[str, Any]) -> dict[str, float]:
        """Estimated µs per call: fixed overhead plus each pass at its request efficiency."""
        per_pass = {
            name: self.pass_us(e["bytes"], e["beats_per_request"])
            for name, e in pattern["passes"].items()
        }
        return {**per_pass, "fixed": self.fixed_us, "total": self.fixed_us + sum(per_pass.values())}

    def fit_fixed(self, pattern: dict[str, Any], measured_us: float) -> float:
        """Set ``fixed_us`` so ``pattern`` is estimated at ``measured_us``; returns it."""
        self.fixed_us = 0.0
        self.fixed_us = max(0.0, measured_us - self.time_us(pattern)["total"])
        return self.fixed_us


#: Silicon anchors: µs per decode call measured on an Alveo U280 (n = 4096, one KV head,
#: queue 16) for an HLS attention core that an agent wrote in one pass. The core is a cost
#: anchor for this model, not an expert-designed baseline.
ANCHORS_US = {
    "dense": {"us": 92.1, "pattern": {"dense": True}},
    "tiled r32 k256": {
        "us": 33.4,
        "pattern": {"layout": 1, "g": 16, "groups": 2, "b": 8, "k_blocks": 32},
    },
    "tiled r16 k256": {
        "us": 27.3,
        "pattern": {"layout": 1, "g": 16, "groups": 1, "b": 8, "k_blocks": 32},
    },
    "tiled r64 k256": {
        "us": 44.3,
        "pattern": {"layout": 1, "g": 16, "groups": 4, "b": 8, "k_blocks": 32},
    },
    "tiled r32 k512": {
        "us": 38.4,
        "pattern": {"layout": 1, "g": 16, "groups": 2, "b": 8, "k_blocks": 64},
    },
    "row-major r32 k256 (2 beats/row)": {
        "us": 140.6,
        "pattern": {
            "layout": 0,
            "g": 16,
            "groups": 2,
            "b": 8,
            "k_blocks": 32,
            "step1_beats_per_row": 2,
        },
    },
}
ANCHOR_SHAPE = {"n": 4096, "d": 128, "elem_bytes": 1}


def anchored_model(curve: list[tuple[float, float]] | None = None) -> HBMModel:
    """An ``HBMModel`` whose fixed overhead is fitted to the dense anchor."""
    hbm = HBMModel(curve=curve) if curve else HBMModel()
    hbm.fit_fixed(access_pattern(0, **ANCHOR_SHAPE, dense=True), ANCHORS_US["dense"]["us"])
    return hbm


def anchor_check(hbm: HBMModel | None = None) -> list[dict[str, Any]]:
    """Estimated vs measured µs for every silicon anchor (the model's honesty table)."""
    hbm = hbm or anchored_model()
    rows = []
    for name, a in ANCHORS_US.items():
        pat = access_pattern(
            a["pattern"].get("layout", 0),
            **ANCHOR_SHAPE,
            **{k: v for k, v in a["pattern"].items() if k != "layout"},
        )
        est = hbm.time_us(pat)["total"]
        rows.append(
            {
                "anchor": name,
                "measured_us": a["us"],
                "estimated_us": est,
                "ratio": est / a["us"],
                "bytes_per_position": pat["bytes_per_position"],
                "requests": pat["requests"],
            }
        )
    return rows


def markdown_table(
    rows: list[dict[str, Any]], columns: list[tuple[str, str]], digits: int = 2
) -> str:
    def fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.{digits}f}" if abs(v) < 1e5 else f"{v:.3g}"
        return str(v)

    lines = ["| " + " | ".join(h for _, h in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r.get(k)) for k, _ in columns) + " |" for r in rows]
    return "\n".join(lines)


__all__ = [
    "ANCHORS_US",
    "ANCHOR_SHAPE",
    "HBMModel",
    "LAYOUT_NAMES",
    "PASSES",
    "access_pattern",
    "anchor_check",
    "anchored_model",
    "markdown_table",
]


# --------------------------------------------------------------------------- tables
#: The sweep points of the hardware study the anchors come from (2026-09-07), copied here
#: so the table can be produced without it. ``r = g·groups``, ``k = b·k_blocks``.
DEFAULT_POINTS = [
    {
        "point": "g=16,groups=2,b=8,k=32,layout=1",
        "g": 16,
        "groups": 2,
        "b": 8,
        "k_blocks": 32,
        "layout": 1,
    },
    {
        "point": "g=16,groups=2,b=8,k=32,layout=0",
        "g": 16,
        "groups": 2,
        "b": 8,
        "k_blocks": 32,
        "layout": 0,
    },
    {
        "point": "g=16,groups=1,b=8,k=32,layout=1",
        "g": 16,
        "groups": 1,
        "b": 8,
        "k_blocks": 32,
        "layout": 1,
    },
    {
        "point": "g=16,groups=4,b=8,k=32,layout=1",
        "g": 16,
        "groups": 4,
        "b": 8,
        "k_blocks": 32,
        "layout": 1,
    },
    {
        "point": "g=4,groups=8,b=8,k=32,layout=1",
        "g": 4,
        "groups": 8,
        "b": 8,
        "k_blocks": 32,
        "layout": 1,
    },
    {
        "point": "g=64,groups=1,b=8,k=32,layout=1",
        "g": 64,
        "groups": 1,
        "b": 8,
        "k_blocks": 32,
        "layout": 1,
    },
    {
        "point": "g=16,groups=2,b=32,k=8,layout=1",
        "g": 16,
        "groups": 2,
        "b": 32,
        "k_blocks": 8,
        "layout": 1,
    },
    {
        "point": "g=16,groups=2,b=16,k=16,layout=1",
        "g": 16,
        "groups": 2,
        "b": 16,
        "k_blocks": 16,
        "layout": 1,
    },
    {
        "point": "g=16,groups=2,b=8,k=64,layout=1",
        "g": 16,
        "groups": 2,
        "b": 8,
        "k_blocks": 64,
        "layout": 1,
    },
]

#: Efficiency curve fitted to the silicon anchors instead of the hardware side's summary: the
#: row-major anchor implies ≈ 31 % at 2 beats/request (140.6 µs) while every tiled anchor
#: (≥ 16 beats/request) sits at ≈ 99 %. No anchor exists at 1 or 4–8 beats: interpolated.
FITTED_CURVE = [(2.0, 0.31), (16.0, 0.99)]


def results_policies(results_dir: str) -> set[str]:
    """Policy names found in the result documents of ``results_dir`` (``hwcost`` reads
    only ``sparq`` stats and refuses a directory without any)."""
    import json
    from pathlib import Path

    found: set[str] = set()
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            doc = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        for entry in (doc.get("injector", {}) or {}).get("per_target", {}).values():
            if isinstance(entry, dict) and entry.get("policy"):
                found.add(entry["policy"])
    return found


def measured_beats_per_row(results_dir: str | None) -> dict[str, float]:
    """Mean row-major step-1 beats per row from result documents' sparq stats (recorded
    under every layout), keyed by ``g=..,groups=..[,perm=<file stem>]`` — the realized
    value replaces the worst case in the table."""
    import json
    from pathlib import Path

    out: dict[str, float] = {}
    if not results_dir:
        return out
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        summary = doc.get("injector", {}).get("summary", {})
        spec = doc.get("injector", {}).get("spec") or {}
        cfg = (spec.get("config") if isinstance(spec, dict) else None) or {}
        if summary.get("mean_hw_step1_beats_per_row") is None:
            continue
        key = f"g={cfg.get('g', 1)},groups={cfg.get('r', 32) // cfg.get('g', 1)}"
        if cfg.get("perm"):
            key += f",perm={Path(cfg['perm']).stem}"
        out[key] = summary["mean_hw_step1_beats_per_row"]
    return out


def cost_table(
    *,
    points: str | list[dict[str, Any]] | None = None,
    results: str | None = None,
    n: int = 4096,
    layouts: str | list[int] = "0,1,2,3",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows of bytes/requests/estimated µs per (point, layout); the estimate under the
    handoff's curve and under the anchor-fitted one, both labelled estimates."""
    import json
    from pathlib import Path

    if isinstance(points, str):
        doc = json.loads(Path(points).read_text())
        pts = [p for p in doc["points"] if p.get("g")]
    else:
        pts = points or DEFAULT_POINTS
    if isinstance(layouts, str):
        layouts = [int(x) for x in layouts.split(",")]
    measured = measured_beats_per_row(results)
    handoff, fitted = anchored_model(), anchored_model(FITTED_CURVE)
    rows: list[dict[str, Any]] = []
    dense = access_pattern(0, n=n, dense=True)
    rows.append(
        {
            "point": "dense",
            "layout_name": "stream",
            "source": "-",
            "bytes_per_position": dense["bytes_per_position"],
            "requests": dense["requests"],
            "beats_per_request": dense["beats_per_request"],
            "k_copies": 1,
            "write_requests": dense["write_per_token"]["requests"],
            "est_us_handoff": handoff.time_us(dense)["total"],
            "est_us_fitted": fitted.time_us(dense)["total"],
        }
    )
    seen = set()
    for p in pts:
        base = f"g={p['g']},groups={p['groups']},b={p['b']},k={p['k_blocks']}"
        if base in seen:
            continue
        seen.add(base)
        for layout in layouts:
            variants = [("worst case", None)]
            if layout == 0:
                key = f"g={p['g']},groups={p['groups']}"
                variants = [(f"measured ({key})", measured[key])] if key in measured else variants
                if key + ",perm" in measured:
                    variants.append((f"measured ({key},perm)", measured[key + ",perm"]))
            for source, bpr in variants:
                pat = access_pattern(
                    layout,
                    n=n,
                    g=p["g"],
                    groups=p["groups"],
                    b=p["b"],
                    k_blocks=p["k_blocks"],
                    step1_beats_per_row=bpr,
                )
                rows.append(
                    {
                        "point": base,
                        "layout": layout,
                        "layout_name": LAYOUT_NAMES[layout],
                        "source": source if layout == 0 else "-",
                        "bytes_per_position": pat["bytes_per_position"],
                        "requests": pat["requests"],
                        "beats_per_request": pat["beats_per_request"],
                        "k_copies": pat["k_copies"],
                        "write_requests": pat["write_per_token"]["requests"],
                        "passes": pat["passes"],
                        "est_us_handoff": handoff.time_us(pat)["total"],
                        "est_us_fitted": fitted.time_us(pat)["total"],
                    }
                )
    notes = [
        f"Estimates: one KV head, n = {n}, int8 cache, 64-byte beats, {handoff.peak_gbps} GB/s "
        f"per pseudo-channel, fixed overhead {handoff.fixed_us:.1f} µs fitted to the dense anchor "
        f"(92.1 µs). 'handoff curve' (the hardware side's summary) = 55 % at 1 beat/request "
        f"→ 99 % at 8+; 'anchor-fitted' = "
        f"31 % at 2 beats/request (row-major anchor, 140.6 µs) → 99 % at 16+. Both are estimates; "
        "the silicon anchors are the only measurements.",
    ]
    return rows, notes


__all__ += [
    "DEFAULT_POINTS",
    "FITTED_CURVE",
    "cost_table",
    "measured_beats_per_row",
    "results_policies",
]
