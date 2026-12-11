"""Shared pieces of the lin4 testbenches: the study's golden model on the path, the
frames of the test points (built by the golden model's job builder, never here), and a
driver for valid-only modules on the Bench grid (drive after the falling edge, read at
ReadOnly). Expected values always come from model/l4.py (rule G5)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in (ROOT / "model", ROOT / "tb"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import l4  # noqa: E402
import l4_unit as U  # noqa: E402

P = l4.P

#: the module benches' points: every kernel shape family, both nibble passes, padding
#: rows, the accumulator bound, 4-bit vectors and each planted defect
POINTS = [
    {"shape": "toyB_qkv", "rows": 5, "seed": 1},
    {"shape": "toyB_down", "rows": 5, "data": "random", "seed": 2},
    {"shape": "toyB_head", "rows": 5, "a4": 1, "seed": 3},
    {"shape": "toyD_gu", "rows": 7, "port": 2, "seed": 4},
    {"shape": "toyD_down", "rows": 4, "port": 1, "seed": 5},
    {"shape": "toyD_head", "rows": 4, "port": 0, "data": "random", "seed": 6},
    {"shape": "l1b_qkv", "rows": 26, "port": 1, "seed": 7},
    {"shape": "l1b_down", "rows": 1, "data": "extreme_neg"},
    {"shape": "l1b_down", "rows": 2, "port": 1, "data": "extreme_pos"},
    {"shape": "l1b_head", "rows": 25, "port": 0, "seed": 8},
    {"shape": "l1b_head", "rows": 1, "data": "extreme_neg"},
    {"shape": "l1b_head", "rows": 2, "port": 3, "seed": 9},
    {"shape": "toyB_gu", "rows": 6, "bad": "row_magic", "seed": 10},
    {"shape": "toyB_o", "rows": 6, "bad": "row_index", "seed": 11},
    {"shape": "toyB_qkv", "rows": 6, "bad": "x_magic", "seed": 12},
    {"shape": "toyD_qkv", "rows": 7, "bad": "cut", "seed": 13},
    {"shape": "toyB_down", "rows": 6, "bad": "cut", "seed": 14},
    {"shape": "l1b_head", "rows": 1, "data": "lo_pos"},
    {"shape": "l1b_head", "rows": 25, "port": 0, "data": "lo_neg"},
    {"shape": "toyB_qkv", "rows": 6, "bad": "layer", "seed": 15},
    {"shape": "toyD_down", "rows": 4, "bad": "din", "seed": 16},
    {"shape": "toyB_gu", "rows": 6, "count": "long", "seed": 17},
    {"shape": "toyB_o", "rows": 6, "count": "off", "seed": 18},
    {"shape": "toyB_head", "rows": 6, "bad": "site_hi", "seed": 19},   # a review: x_err
]


def frames(points=POINTS):
    """(activation words, weight words, run configuration) of each point."""
    return [U.frame(pt) for pt in points]


def cfg_drive(rc):
    """The lane group's configuration inputs for a run."""
    return {"cfg_port": rc.port, "cfg_nports": rc.nports, "cfg_layer": rc.layer,
            "cfg_rows": rc.rows or 0, "cfg_rows_en": int(rc.rows is not None)}


def items(words):
    """Bench.send items of one frame: data and last."""
    return [{"data": w, "last": int(i == len(words) - 1)} for i, w in enumerate(words)]


def pack(fields, width):
    """Fields of ``width`` bits packed little end first (a lane vector)."""
    v = 0
    for i, f in enumerate(fields):
        v |= (int(f) & l4.mask(width)) << (width * i)
    return v


async def run_cycles(bench, drives, reads, signed=()):
    """Drive ``drives[k]`` (a dict of input values) in cycle k and read ``reads`` at that
    cycle's settled point; returns one dict of reads per cycle. A registered output read
    in cycle k shows the inputs of earlier cycles."""
    out = []
    for d in drives:
        out.append(await bench.peek_many(d, reads, signed=signed))
    return out
