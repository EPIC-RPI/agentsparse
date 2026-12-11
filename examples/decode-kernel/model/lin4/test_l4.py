"""Tests of model/l4.py: the contract's worked example (section 1), the module goldens
composed into the lane group's golden, the stream packers, and the accumulator bound."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dk_vendor as V  # noqa: E402
import l4  # noqa: E402
import l4_unit as U  # noqa: E402

P = l4.P


# ---- contract section 1 -------------------------------------------------------------


def test_worked_example_a_arithmetic():
    acc = V.lin_acc(np.array([[3, -2, 7, -8]]), np.array([[40000, 50000]]),
                    np.array([-4, 2, 11, 0]), 2)
    assert int(acc[0]) == 3_210_000


def _example_frames():
    codes = np.full(64, 100)
    codes[[0, 1, 32, 33]] = [96, 102, 111, 100]
    xw = l4.xq_words(codes, 100, site=0)
    w = np.zeros((6, 64), dtype=np.int8)
    w[5, [0, 1, 32, 33]] = [3, -2, 7, -8]
    m = np.zeros((6, 2), dtype=np.uint16)
    m[5] = [40000, 50000]
    e = np.zeros(6, dtype=np.int8)
    e[5] = 20
    row = V.block_row(l4.vendor_cfg(), "qkv", 1, 5, w, m, e)
    return xw, l4.words_of(row)


def test_worked_example_b_formats():
    xw, ww = _example_frames()
    assert xw[0] == (100 << 32) | (0 << 48) | (64 << 64) | (0x58510001 << 96)
    assert len(xw) == 3 and len(ww) == 3
    assert ww[0] == 5 | (20 << 32) | (1 << 48) | (0xD4C1 << 80) | (64 << 96)  # d_in: U10
    assert ww[1] & 0xFFFFFFFF == 0xC3509C40 and ww[1] >> 32 == 0
    assert ww[2] & 0xFF == 0xE3 and (ww[2] >> 128) & 0xFF == 0x87
    assert ww[2] & ~((0xFF) | (0xFF << 128)) == 0
    rows = l4.lane_rows(xw, ww, l4.RunCfg(port=5, nports=24, layer=1, rows=1))
    assert rows == [(0x30FB10 | (0x14 << 48) | (5 << 64), 1)]


def test_worked_example_c_head_two_passes():
    hi = np.zeros((1, 64), dtype=np.int8)
    lo = np.zeros((1, 64), dtype=np.uint8)
    hi[0, 0], lo[0, 0] = -7, 12
    assert 16 * -7 + 12 == -100
    codes = np.full(64, 50)
    codes[0] = 53                                       # xd = 3 at column 0, z = 50
    xw = l4.xq_words(codes, 50, site=4)
    row = V.head_row(l4.vendor_cfg(d_model=64, layers=2), 0, hi, lo,
                     np.array([1], np.uint16), np.array([0], np.int8), False)
    (word, last), = l4.lane_rows(xw, l4.words_of(row), l4.RunCfg(0, 2, layer=2, rows=1))
    assert l4.sext(word & l4.MASK48, 48) == -300 and last == 1
    assert (word >> 97) & 1 == 1 and (word >> 98) & 1 == 0  # head flag, no header error


# ---- packers and frames -------------------------------------------------------------


@pytest.mark.parametrize("shape", sorted(U.SHAPES))
def test_row_lengths_are_the_kernels(shape):
    """ROW_BEATS (K 3.3): 37 at 2,048, 145 at 8,192, 65 for the l1b head."""
    name, d_in, nports, _ = U.SHAPES[shape]
    xw, ww, rc = U.frame({"shape": shape, "rows": nports + 1, "seed": 1})
    nm, nc = l4.row_beats(d_in, name == "head")
    assert len(ww) == (1 + nm + nc) * rc.rows == (1 + nm + nc) * 2
    assert len(xw) == 1 + d_in // 32
    want = {"l1b_qkv": 37, "l1b_down": 145, "l1b_head": 65}.get(shape)
    if want:
        assert 1 + nm + nc == want


def test_padding_rows_are_marked_and_zero():
    xw, ww, rc = U.frame({"shape": "toyD_gu", "rows": 7, "port": 2, "seed": 3})
    rows = l4.lane_rows(xw, ww, rc)
    assert [(w >> 64) & 0xFFFFFFFF for w, _ in rows] == [2, 5, 8]
    assert [(w >> 96) & 1 for w, _ in rows] == [0, 0, 1]          # row 8 >= 7: padding
    assert rows[-1][0] & l4.MASK48 == 0 and rows[-1][1] == 1
    assert all(((w >> 98) & 7) == 0 for w, _ in rows)


def test_header_and_frame_flags():
    for bad, bit in (("row_magic", 98), ("row_index", 98), ("x_magic", 100), ("cut", 99),
                     ("layer", 98), ("din", 98)):
        xw, ww, rc = U.frame({"shape": "toyB_qkv", "rows": 6, "bad": bad, "seed": 2})
        rows = l4.lane_rows(xw, ww, rc)
        flagged = [(w >> bit) & 1 for w, _ in rows]
        assert any(flagged), bad
        if bad in ("row_magic", "row_index"):
            assert flagged == [0, 1, 0]
            assert rows[1][0] & l4.MASK48 == 0          # a flagged row carries acc 0
        if bad == "cut":
            assert flagged == [0, 0, 1] and not (rows[-1][0] >> 101) & 1  # count agrees
        if bad in ("layer", "din", "x_magic"):
            assert flagged == [1, 1, 1] and all(w & l4.MASK48 == 0 for w, _ in rows)


def test_empty_frames_and_counts():
    """S1 and U4: a frame without weights gives one flagged word; a run's count and its
    w_last disagreeing flags the final row."""
    for bad in ("no_w", "x_hdr"):
        xw, ww, rc = U.frame({"shape": "toyB_qkv", "rows": 6, "bad": bad})
        x, w = l4.demux(xw + ww)
        assert w == [0]
        (word, last), = l4.lane_rows(x, w, rc)
        assert last == 1 and (word >> 98) & 3 == 3       # hdr_err and frm_err
    xw, ww, rc = U.frame({"shape": "toyB_qkv", "rows": 6, "count": "long"})
    rows = l4.lane_rows(xw, ww, rc)
    assert [(w >> 101) & 1 for w, _ in rows] == [0, 0, 1] and rows[-1][1] == 1


def test_a_refused_run_reads_its_whole_frame():
    """REVISED K1 (the kernel contract's 3.9): a run reads exactly one weight frame, to
    w_last, whatever it flags, and writes one output frame; the good run after it gives
    what it gives alone. A run that ends by count (2 of 3 rows) drops its third row; a run
    of 0 declared rows writes one flagged word and drops its frame (the producer's
    one-word stub)."""
    xw, ww, rc = U.frame({"shape": "toyB_qkv", "rows": 6})
    beats = [(w, int(i == len(ww) - 1)) for i, w in enumerate(ww)]
    alone = l4.lane_rows(xw, ww, rc)
    assert len(alone) == 3
    short = l4.RunCfg(rc.port, rc.nports, rc.layer, rows=2)
    out = l4.lane_session([(xw, short), (xw, rc)], beats + beats)
    assert [la for _, la in out] == [0, 1, 0, 0, 1]
    assert (out[1][0] >> 101) & 1 == 1 and out[2:] == alone
    zero = l4.RunCfg(rc.port, rc.nports, rc.layer, 0)
    out = l4.lane_session([(xw, zero), (xw, rc)], [(0, 1)] + beats)
    assert out[0][1] == 1 and (out[0][0] >> 98) & 1 and (out[0][0] >> 101) & 1
    assert out[1:] == alone
    for count, n in (("short", 2), ("zero", 0)):
        xs, ws, rs = U.frame({"shape": "toyB_qkv", "rows": 6, "count": count})
        assert rs.rows == n
        x, w = l4.demux(xs + ws)
        rows = l4.lane_rows(x, w, rs)
        assert len(rows) == max(n, 1) and rows[-1][1] == 1 and (rows[-1][0] >> 101) & 1
    plan = l4.beat_plan(ww, [False] * 3, 2)             # row control stops; it cuts
    assert len(plan) == len(ww) - 3 and plan[-1]["cut"] and not plan[-1]["frm"]
    assert l4.beat_plan(ww, [False] * 3, 0)[0]["cut"] and not l4.beat_plan([0], [], 0)[0]["cut"]
    assert not any(d.get("cut") for d in l4.beat_plan(ww, [False] * 3, 3))
    assert l4.wdrain(ww, None) == beats and l4.wdrain(ww, 6) == beats[:6]
    assert l4.wdrain([7, 8], 1) == [(7, 0)]


def test_demux_splits_at_the_header_count():
    xw, ww, _ = U.frame({"shape": "toyD_down", "rows": 4})
    assert l4.demux(xw + ww) == (xw, ww)


# ---- the accumulator bound (K 3.3; decode-kernel test_dk_bounds.py) ----------


def _signed_bits(v: int) -> int:
    return (abs(v) - (1 if v < 0 else 0)).bit_length() + 1


@pytest.mark.parametrize("shape, data, need", [
    ("l1b_qkv", "extreme_neg", 39), ("l1b_down", "extreme_neg", 41),
    ("l1b_down", "extreme_pos", 41), ("l1b_head", "extreme_neg", 43),
    ("l1b_head", "extreme_pos", 43), ("l1b_head", "lo_pos", 43), ("l1b_head", "lo_neg", 43)])
def test_extreme_rows_reach_the_bound(shape, data, need):
    xw, ww, rc = U.frame({"shape": shape, "rows": 1, "data": data})
    (word, _), = l4.lane_rows(xw, ww, rc)
    acc = l4.sext(word & l4.MASK48, 48)
    assert _signed_bits(acc) == need
    w8 = {"extreme_neg": -128, "extreme_pos": -128, "lo_pos": 127, "lo_neg": 127}[data]
    if shape == "l1b_head":
        sign = 1 if data in ("extreme_neg", "lo_pos") else -1
        assert acc == sign * w8 * 255 * 2048 * 65535
    assert l4.sext(acc, need - 1) != acc              # one bit fewer wraps


# ---- the module goldens compose into the lane group's golden ------------------------


def _compose(xw, ww, rc):
    """The lane group's output from the module goldens, in the hardware's order."""
    ld = l4.xload(xw)
    xram = dict(ld["writes"])
    n = l4.parse_x(xw)["n"]
    hdrs, k = [], 0                                    # the run's headers, as row control
    while k < len(ww) and (rc.rows is None or len(hdrs) < rc.rows):  # meets them
        hdrs.append(ww[k])
        k += l4.row_length(l4.parse_header(ww[k]))
    errs = [l4.hcheck(h, ld["site"], l4.expected_row(rc.port, rc.nports, i), rc.layer, n)
            for i, h in enumerate(hdrs)]
    plan = l4.beat_plan(ww, [e or bool(ld["x_err"]) for e in errs], rc.rows)
    mram: dict[int, int] = {}
    beats, metas = [], []
    exp_i = 0
    for word, d in zip(ww, plan, strict=False):
        if d["hdr"]:
            metas.append((l4.parse_header(word), errs[exp_i]))
            exp_i += 1
        if d["mw"] is not None:
            mram[d["mw"]] = word
        if not d["dp"]:
            continue
        wq = l4.slice_beat(word, d["lo"], d["zero"])
        xrow = xram.get(d["xr"], 0) if d["xr"] is not None else 0
        xd = [l4.sext(xrow >> (P["XD_W"] * c), P["XD_W"]) for c in range(l4.lanes())]
        prod = [l4.sext(a * b, P["PROD_W"]) for a, b in zip(wq, xd, strict=True)]
        g0, g1 = sum(prod[:32]), sum(prod[32:])
        if d["zero"]:
            m0 = m1 = 0
        else:
            m0, m1 = l4.mpick(mram.get(d["mr"], 0), d["msel"], d["head"], d["m_row"])
        beats.append((d["first"], d["last"], l4.gscale(g0, g1, m0, m1, d["shift"]),
                      d["frm"], d["end"], d["cnt"]))
    sums = l4.acc_rows([(f, la, v) for f, la, v, *_ in beats], P["ACC_W"])
    ends = [(fr, en, cn) for _, la, _, fr, en, cn in beats if la]
    return [(l4.row_word(a, h, he, fr, ld["x_err"], cn), int(en))
            for a, (h, he), (fr, en, cn) in zip(sums, metas, ends, strict=True)]


@pytest.mark.parametrize("point", [
    {"shape": "toyB_qkv", "rows": 5, "seed": 1},
    {"shape": "toyB_down", "rows": 5, "data": "random", "seed": 2},
    {"shape": "toyB_head", "rows": 5, "data": "random", "seed": 3, "a4": 1},
    {"shape": "toyD_down", "rows": 7, "port": 1, "seed": 4},
    {"shape": "toyD_head", "rows": 7, "port": 2, "seed": 5},
    {"shape": "l1b_down", "rows": 1, "data": "extreme_neg"},
    {"shape": "l1b_head", "rows": 1, "data": "extreme_pos"},
    {"shape": "toyB_gu", "rows": 6, "bad": "cut", "seed": 6},
    {"shape": "toyB_head", "rows": 6, "bad": "row_index", "seed": 7},
    {"shape": "toyB_qkv", "rows": 6, "bad": "din", "seed": 8},
    {"shape": "toyB_qkv", "rows": 6, "count": "long", "seed": 9},
    {"shape": "toyB_down", "rows": 6, "count": "off", "seed": 10},
    {"shape": "l1b_head", "rows": 1, "data": "lo_neg"},
])
def test_modules_compose(point):
    xw, ww, rc = U.frame(point)
    assert _compose(xw, ww, rc) == l4.lane_rows(xw, ww, rc)


def test_runctl_and_rslice():
    assert l4.runctl(3, 3) == [(True, False, False), (True, False, False),
                               (True, True, False)]
    assert l4.runctl(None, 2) == [(False, False, False)] * 2
    assert l4.runctl(0, 1) == [(True, False, True)]
    assert l4.rslice([3, 1, 2]) == [3, 1, 2]


def test_credit_and_delay():
    ev = [(True, False)] * 3 + [(False, True), (True, True), (False, False)]
    assert l4.credit(ev, 2) == [(True, 0), (True, 1), (False, 2), (False, 3), (False, 2),
                                (False, 2)]
    assert l4.delay([1, 2], 3) == [None, None, None, 1, 2]


def test_acc_rows_wraps_at_its_width():
    assert l4.acc_rows([(True, False, 5), (False, True, 7)], 48) == [12]
    assert l4.acc_rows([(True, True, 1 << 41)], 42) == [-(1 << 41)]


def test_site_high_byte_is_a_malformed_vector():
    """a review: the S8 site is 16 bits; a site with the right low byte and a
    nonzero high byte (0x0104 before head rows) flags the vector (x_err, every row acc 0)
    instead of passing as site 4; the same frame with the plain site passes."""
    xw, ww, rc = U.frame({"shape": "toyB_head", "rows": 6, "bad": "site_hi"})
    assert (xw[0] >> 48) & 0xFFFF == 0x0104 and l4.parse_x(xw)["x_err"]
    rows = l4.lane_rows(xw, ww, rc)
    assert all((w >> 100) & 1 and w & l4.MASK48 == 0 for w, _ in rows)
    xg, wg, rg = U.frame({"shape": "toyB_head", "rows": 6})
    assert not l4.parse_x(xg)["x_err"] and not any((w >> 100) & 1 for w, _ in
                                                    l4.lane_rows(xg, wg, rg))
    assert l4.xload(xw)["site"] == 4 and l4.xload(xw)["x_err"] == 1

