"""Golden model of the lin4 lane group (contract.md): one function per hardware module,
the activation-stream packer (S8), the weight-stream builder (the kernel packer's rows,
vendored in ``dk_vendor``) and the lane group's golden ``lane_rows``.

``lane_rows`` is the reference the hardware is judged against. Its arithmetic is the
kernel emulator's, not a restatement: block rows go through the vendored ``lin_acc``,
head rows through the emulator's ``lm_head`` expression ``m_row * ((16 hi + lo) @ xd)``
(``model/test_dk_vendor.py`` checks both against the kernel study). The per-module
functions below (``xload`` .. ``row_word``) describe what each module does; the test
``test_l4.py::test_modules_compose`` shows that composing them gives ``lane_rows``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import dk_vendor as V  # noqa: E402

P = config.PARAMS

# format constants of the kernel contract (K 3.2 S8, 3.3)
MAGIC_X = V.MAGIC_XQ     # xq header magic, bits [127:96]
MAGIC_ROW = V.MAGIC_ROW  # weight row header magic, bits [95:80]
MAT_HEAD = V.C.MATRIX["head"]
MASK48 = (1 << 48) - 1
WORD_BYTES = 32          # a 256-bit word


def lanes() -> int:
    return P["BEAT_W"] // 4


def mask(bits: int) -> int:
    return (1 << bits) - 1


def sext(v: int, bits: int) -> int:
    """The two's complement value of the low ``bits`` bits of ``v``."""
    v &= mask(bits)
    return v - (1 << bits) if v >> (bits - 1) else v


# ======================================================================================
# stream words
# ======================================================================================


def words_of(data: bytes) -> list[int]:
    """256-bit little-endian words of a byte image (the kernel's word order, K 3)."""
    wb = P["BEAT_W"] // 8
    assert len(data) % wb == 0
    return [int.from_bytes(data[i:i + wb], "little") for i in range(0, len(data), wb)]


#: the activation stream S8 of one vector: the kernel packer's writer (vendored; U9,
#: adopted by the kernel draft at the vendored commit)
xq_words = V.xq_words


def vendor_cfg(d_model: int = 0, layers: int = 0) -> SimpleNamespace:
    """The configuration fields the vendored row writers read."""
    return SimpleNamespace(M_W=P["M_W"], BEAT_W=P["BEAT_W"], L=layers, D_MODEL=d_model)


@dataclass
class Matrix:
    """One matrix as the kernel's export holds it (``dk_emu.make_tensors`` names): block
    rows ``w`` int4 codes ``[rows, d_in]``, ``m`` uint16 ``[rows, d_in / GROUP]``, ``e``
    int8 ``[rows]``; or a head with ``hi``, ``lo`` ``[rows, d_in]``, ``m`` ``[rows]``,
    ``e`` ``[rows]``."""

    name: str
    layer: int
    d_in: int
    rows: int
    w: np.ndarray | None = None
    m: np.ndarray | None = None
    e: np.ndarray | None = None
    hi: np.ndarray | None = None
    lo: np.ndarray | None = None
    layers: int = 2          # the model's L, written in a head row's layer byte
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def head(self) -> bool:
        return self.name == "head"


# ======================================================================================
# the lane group's golden
# ======================================================================================

#: header field d_in, bits [111:96] (U10: proposed by this study, adopted by the kernel
#: draft at the vendored commit, written by the kernel's ``header``)
DIN_LSB = 96


def port_stream(mat: Matrix, port: int, nports: int) -> bytes:
    """The bytes of port ``port``'s stripe of one matrix, as the kernel's ``dk_pack.pack``
    writes them: rows ``r = port, port + P, ...`` of the matrix padded with zero rows to a
    multiple of ``P``; padding rows are a header with ``pad = 1`` and zero words; every
    header carries the row's d_in."""
    padded = -(-mat.rows // nports) * nports
    cfg = vendor_cfg(d_model=mat.d_in, layers=mat.layers)
    out = bytearray()
    for r in range(port, padded, nports):
        if mat.head:
            out += V.head_row(cfg, r, mat.hi, mat.lo, mat.m, mat.e, r >= mat.rows)
        elif r < mat.rows:
            out += V.block_row(cfg, mat.name, mat.layer, r, mat.w, mat.m, mat.e)
        else:  # dk_pack.pack's padding row of a block matrix
            out += V.header(r, 0, V.C.MATRIX[mat.name], mat.layer, d_in=mat.d_in, pad=True) + \
                V.mantissa_words(np.zeros(mat.d_in // P["GROUP"], np.uint16), cfg) + \
                bytes(mat.d_in // 2)
    return bytes(out)


def rows_on_port(rows: int, nports: int) -> int:
    """Rows a port's stripe carries, padding included (the run's declared count, U4)."""
    return -(-rows // nports)


def parse_x(xwords: list[int]) -> dict[str, Any]:
    """The activation frame: header fields, the operands ``xd = code - z`` of the code
    words received, and the frame's error flag (U7)."""
    h = xwords[0]
    z, site, n, magic = (h >> 32) & 0xFF, (h >> 48) & 0xFFFF, (h >> 64) & mask(32), h >> 96
    per = P["BEAT_W"] // 8
    codes = [(w >> (8 * j)) & 0xFF for w in xwords[1:] for j in range(per)]
    # site is a 16-bit field; the lane group keeps its low byte, so a nonzero high byte
    # is a malformed frame (U7), never cut to its low byte (a review)
    bad = (magic != MAGIC_X or n == 0 or n % lanes() != 0 or n > P["D_IN_MAX"]
           or len(xwords) - 1 != n // per or site >> P["SITE_W"] != 0)
    return {"z": z, "site": site, "n": n, "a4": (h >> 40) & 1, "x_err": bad,
            "xd": np.array(codes, dtype=np.int64) - z}


def parse_header(word: int) -> dict[str, int]:
    """The fields of a weight row header (K 3.3, and the proposed d_in of U10). ``e`` is
    the row exponent's byte as stored: it is int8 (K 3.3), and the lane group only
    carries it through to the row word, so it is returned unsigned here; a reader that
    uses its value must sign-extend it (``sext(e, 8)``)."""
    return {"row": word & mask(32), "e": (word >> 32) & 0xFF, "matrix": (word >> 40) & 0xFF,
            "layer": (word >> 48) & 0xFF, "pad": (word >> 56) & 1, "head": (word >> 57) & 1,
            "m_row": (word >> 64) & 0xFFFF, "magic": (word >> 80) & 0xFFFF,
            "d_in": (word >> DIN_LSB) & mask(P["DIN_W"])}


def din_ok(d_in: int) -> bool:
    """A d_in the group can lay a row out by (U10)."""
    return d_in > 0 and d_in % lanes() == 0 and d_in <= P["D_IN_MAX"]


def row_beats(n: int, head: bool) -> tuple[int, int]:
    """(mantissa words, code words) of a row at ``n`` columns (K 3.3)."""
    nl = n // lanes()
    if head:
        return 0, 2 * nl
    return -(-(n // P["GROUP"]) * P["M_W"] // P["BEAT_W"]), nl


def row_length(h: dict[str, int]) -> int:
    """Words of a row as its own header lays it out (U10): a header whose d_in the group
    cannot use is a row of one word."""
    if not din_ok(h["d_in"]):
        return 1
    nm, nc = row_beats(h["d_in"], bool(h["head"]))
    return 1 + nm + nc


def nibbles(word: int, signed: bool) -> list[int]:
    out = []
    for c in range(lanes()):
        v = (word >> (4 * c)) & 0xF
        out.append(v - 16 if signed and v >= 8 else v)
    return out


def row_acc(h: dict[str, int], body: list[int], n: int, xd: np.ndarray) -> int:
    """The exact accumulation of one row from its received words (missing words count as
    zero words, U6), by the kernel emulator's arithmetic."""
    nm, nc = row_beats(n, bool(h["head"]))
    body = body + [0] * (nm + nc - len(body))
    nl = n // lanes()
    if h["head"]:
        hi = np.array([v for w in body[:nl] for v in nibbles(w, True)], dtype=np.int64)
        lo = np.array([v for w in body[nl:2 * nl] for v in nibbles(w, False)], dtype=np.int64)
        w_head = 16 * hi + lo                          # dk_emu: DkEmulator.w_head
        return int(np.int64(h["m_row"]) * (w_head @ xd.astype(np.int64)))  # lm_head
    groups = n // P["GROUP"]
    m = np.array([(body[g * P["M_W"] // P["BEAT_W"]] >> (P["M_W"] * (g % 16))) & 0xFFFF
                  for g in range(groups)], dtype=np.int64)
    w = np.array([v for word in body[nm:nm + nc] for v in nibbles(word, True)],
                 dtype=np.int64)
    return int(V.lin_acc(w[None, :], m[None, :], xd, P["GROUP"])[0])


def row_word(acc: int, h: dict[str, int], hdr_err: bool, frm_err: bool, x_err: bool,
             cnt_err: bool = False) -> int:
    """Golden of ``l4_emit``: the row word (contract 3.2, U3)."""
    return (acc & MASK48) | (h["e"] << 48) | (h["matrix"] << 56) | (h["row"] << 64) | \
        (h["pad"] << 96) | (h["head"] << 97) | (int(hdr_err) << 98) | \
        (int(frm_err) << 99) | (int(x_err) << 100) | (int(cnt_err) << 101)


def hcheck(word: int, site: int, exp_row: int, layer: int | None = None,
           n: int | None = None) -> bool:
    """Golden of ``l4_hcheck``: the header mismatch of U5 and U10 (magic, matrix against
    the vector's site, head flag against the matrix, row index against the expected one,
    layer against the run's, d_in against the vector's n). ``layer`` / ``n`` None: not
    compared (the module bench of the earlier fields)."""
    h = parse_header(word)
    bad = (h["magic"] != MAGIC_ROW or h["matrix"] != (site & 0xFF)
           or h["head"] != int(h["matrix"] == MAT_HEAD) or h["row"] != (exp_row & mask(32)))
    if layer is not None:
        bad = bad or h["layer"] != (layer & 0xFF)
    if n is not None:
        bad = bad or h["d_in"] != ((n >> 6) & mask(P["NCODE_W"])) << 6
    return bad


def expected_row(port: int, nports: int, i: int) -> int:
    """The row index the ``i``-th row of a run on port ``port`` must carry (U5)."""
    return (port + i * nports) & mask(32)


@dataclass
class RunCfg:
    """The configuration a run is started with (contract 2.1): the group's port and the
    port count, the layer its rows must name, and the rows it carries (None: the run ends
    on w_last alone)."""

    port: int
    nports: int
    layer: int
    rows: int | None = None


EMPTY_HDR = {"row": 0, "e": 0, "matrix": 0, "layer": 0, "pad": 0, "head": 0, "m_row": 0,
             "magic": 0, "d_in": 0}


def lane_session(runs: list[tuple[list[int], RunCfg]], wbeats: list[tuple[int, int]]
                 ) -> list[tuple[int, int]]:
    """The lane group's output for a sequence of runs: each run loads its activation
    frame, then reads exactly one weight frame ``(word, last)`` of the one weight stream,
    to and including the beat with ``w_last`` (REVISED K1: the kernel contract's 3.9 read
    rule). Its rows end at ``w_last`` or, with a declared count, at its last row,
    whichever comes first (U4); a run that reaches its count first takes and drops the
    frame's remaining beats. Per row one ``(row word, last)``; ``last`` on the run's final
    row, so every run writes one output frame.

    Rules (contract 3.2, 5.2): a row is as long as its own header's d_in lays it out
    (U10; an unusable d_in makes a header-only row); a row whose header fails the check
    (U5, U10) or whose vector is flagged (U7) carries acc 0; ``w_last`` before a row's last
    word cuts it (``frm_err``, the sum so far); a run whose ``w_last`` and count disagree
    flags its final row (``cnt_err``); a run declared with 0 rows emits one word flagged
    ``hdr_err`` and ``cnt_err`` and drops its weight frame.

    An entry ``(xwords, None)`` is a frame loaded with no run after it: the group loads it
    and the next entry's frame replaces it (a second ``LOADX`` before a ``RUN``: kernel
    contract 2.3, ``dk_graph``; the run uses the last frame loaded, whole: its operands,
    length, site and error flag)."""
    out: list[tuple[int, int]] = []
    k = 0
    for xwords, cfg in runs:
        if cfg is None:      # loaded and never run: the next frame replaces it
            continue
        x = parse_x(xwords)
        n, xd = x["n"], x["xd"]
        if cfg.rows == 0:
            out.append((row_word(0, EMPTY_HDR, True, False, x["x_err"], True), 1))
            k = _drain(wbeats, k)
            continue
        i = 0
        while True:
            word, last = wbeats[k]
            h = parse_header(word)
            length = row_length(h)
            seg = []
            while True:
                seg.append(wbeats[k])
                k += 1
                if seg[-1][1] or len(seg) == length:
                    break
            cut = bool(seg[-1][1]) and (len(seg) < length or not din_ok(h["d_in"]))
            err = hcheck(word, x["site"], expected_row(cfg.port, cfg.nports, i), cfg.layer, n)
            bad = err or x["x_err"]
            acc = 0 if bad else row_acc(h, [w for w, _ in seg[1:]], n, xd)
            i += 1
            by_last = bool(seg[-1][1])
            by_count = cfg.rows is not None and i == cfg.rows
            end = by_last or by_count
            cnt = end and cfg.rows is not None and by_last != by_count
            out.append((row_word(acc, h, err, cut, x["x_err"], cnt), int(end)))
            if end:
                if not by_last:
                    k = _drain(wbeats, k)
                break
    return out


def _drain(wbeats: list[tuple[int, int]], k: int) -> int:
    """The index after the rest of the frame that starts at ``k``: its beats up to and
    including the one with ``w_last`` are taken and dropped (REVISED K1)."""
    while True:
        _, last = wbeats[k]
        k += 1
        if last:
            return k


def lane_rows(xwords: list[int], wwords: list[int], cfg: RunCfg) -> list[tuple[int, int]]:
    """One run of ``lane_session``: the weight frame ``wwords`` with ``w_last`` on its
    final word."""
    beats = [(w, int(i == len(wwords) - 1)) for i, w in enumerate(wwords)]
    return lane_session([(xwords, cfg)], beats)


# ======================================================================================
# one function per module
# ======================================================================================


def xload(xwords: list[int]) -> dict[str, Any]:
    """Golden of ``l4_xload``: the RAM writes ``(address, row)`` of one activation frame
    (lane ``l``'s operand at bits ``[XD_W l +: XD_W]`` of a ``LANES``-operand row, two code
    words a row, written when the second arrives) and the fields it hands on: ``n / 64``
    (``NCODE_W`` bits of it), the site's low byte and the error flag (U7)."""
    x = parse_x(xwords)
    per = P["BEAT_W"] // 8
    xw = P["XD_W"]
    writes = []
    half = 0
    for j, word in enumerate(xwords[1:]):
        ops = 0
        for c in range(per):
            ops |= ((((word >> (8 * c)) & 0xFF) - x["z"]) & mask(xw)) << (xw * c)
        if j % 2 == 0:
            half = ops
        else:
            writes.append(((j // 2) & mask(P["XRAM_AW"]), half | (ops << (xw * per))))
    return {"writes": writes, "n64": (x["n"] >> 6) & mask(P["NCODE_W"]),
            "site": x["site"] & 0xFF, "x_err": int(x["x_err"])}


def beat_plan(wwords: list[int], bad: list[bool], cfg_rows: int | None = None
              ) -> list[dict[str, Any]]:
    """Golden of ``l4_rowctl``: per beat it takes in one run (``wwords``, ``w_last`` on the
    final word, or the run's declared count ``cfg_rows`` reached first), what row control
    does that cycle (``hdr``: a header taken; ``mw``: mantissa buffer write address;
    ``dp``: a beat for the datapath, with the slicer's ``lo`` and ``zero`` and the RAM read
    addresses ``xr`` and ``mr``) and the beat's descriptor (``first``, ``last``, ``end``,
    ``frm``, ``cnt``, ``shift``, ``msel``, ``head``, ``m_row``; None where the datapath does
    not read it). ``bad[i]``: the check's verdict on the run's ``i``-th header. A run of 0
    declared rows takes its frame's first beat as one header beat of zeros (``bt0``;
    REVISED K1: before, it took no beat). ``cut`` (on a row's last beat): the run ended
    before ``w_last``, so ``l4_wdrain`` drops the frame's rest (REVISED K1)."""
    if cfg_rows == 0:
        return [{"hdr": True, "mw": None, "dp": True, "first": True, "last": True,
                 "end": True, "frm": False, "cnt": True, "zero": True, "lo": False,
                 "shift": False, "xr": None, "mr": None, "msel": None, "head": None,
                 "m_row": None, "cut": len(wwords) > 1, "bt0": True}]
    out = []
    state, cnt, head, m_row, n64, nmant, rbad, i = "HDR", 0, 0, 0, 0, 0, False, 0
    for k, word in enumerate(wwords):
        last_in = k == len(wwords) - 1
        d: dict[str, Any] = {"hdr": state == "HDR", "mw": None, "dp": False}
        row_end = False
        valid_end = False
        if state == "HDR":
            h = parse_header(word)
            head, m_row, rbad = h["head"], h["m_row"], bad[i]
            ok = din_ok(h["d_in"])
            n64 = (h["d_in"] >> 6) & mask(P["NCODE_W"])
            nmant = (n64 + 7) >> 3
            i += 1
            cnt = 0
            if not ok or last_in:
                row_end = True
                d.update(dp=True, first=True, zero=True, lo=False, shift=False, xr=None,
                         mr=None, msel=None, head=None, m_row=None)
            nxt = "CODE" if head else "MANT"
        elif state == "MANT":
            d["mw"] = cnt
            nxt = "CODE" if cnt == nmant - 1 else "MANT"
            cnt = 0 if nxt == "CODE" else cnt + 1
            if last_in:
                row_end = True
                d.update(dp=True, first=True, zero=True, lo=False, shift=False, xr=None,
                         mr=None, msel=None, head=None, m_row=None)
        else:
            ncode = 2 * n64 if head else n64
            code_last = cnt == ncode - 1
            lo = bool(head and cnt >= n64)
            d.update(dp=True, first=cnt == 0, zero=rbad, lo=lo,
                     shift=bool(head and cnt < n64),
                     xr=(cnt - n64 if lo else cnt) & mask(P["XRAM_AW"]),
                     mr=(cnt >> 3) & mask(P["MRAM_AW"]), msel=cnt & 7,
                     head=None if rbad else head, m_row=None if rbad else m_row)
            row_end = code_last or last_in
            valid_end = code_last
            nxt = "HDR" if code_last else "CODE"
            cnt = 0 if code_last else cnt + 1
        if row_end:
            by_count = cfg_rows is not None and i == cfg_rows
            run_end = last_in or by_count
            d.update(last=True, end=run_end, frm=last_in and not valid_end,
                     cnt=run_end and cfg_rows is not None and last_in != by_count,
                     cut=run_end and not last_in)
            nxt = "LOAD" if run_end else "HDR"
        elif d["dp"]:
            d.update(last=False, end=False, frm=False, cnt=False, cut=False)
        out.append(d)
        state = nxt
        if state == "LOAD":
            break
    return out


def wdrain(frame: list[int], took: int | None) -> list[tuple[int, int]]:
    """Golden of ``l4_wdrain``: the beats ``(word, last)`` of one weight frame that row
    control sees: all of them when its run reads to ``w_last`` (``took`` None), else the
    first ``took`` (its run ended with that beat and pulsed ``cut``; 1 for a run of no
    rows). The rest is taken and dropped, so the next frame reaches row control whole
    (REVISED K1)."""
    beats = [(w, int(i == len(frame) - 1)) for i, w in enumerate(frame)]
    return beats if took is None else beats[:took]


def runctl(rows: int | None, ends: int) -> list[tuple[bool, bool, bool]]:
    """Golden of ``l4_runctl``: after a run start with ``rows`` declared (None: no
    count), per row ``i < ends``: ``(count_on, last_row, empty)`` while the run's ``i``-th
    row is in progress."""
    on = rows is not None
    return [(on, on and i + 1 == rows, on and rows == 0) for i in range(ends)]


def rslice(items: list[Any]) -> list[Any]:
    """Golden of ``l4_rslice``: a register slice passes every item unchanged, in order."""
    return list(items)


def credit(events: list[tuple[bool, bool]], rowq: int) -> list[tuple[bool, int]]:
    """Golden of ``l4_credit``: per cycle ``(admit, retire)`` in, ``(ok, count)`` out
    (``count`` the rows in flight at the start of the cycle, ``ok = count < rowq``)."""
    out, count = [], 0
    for admit, retire in events:
        out.append((count < rowq, count))
        count += int(admit) - int(retire)
    return out


def slice_beat(word: int, lo: bool, zero: bool) -> list[int]:
    """Golden of ``l4_slice``: the 64 lane weight operands of a beat (signed nibbles; the
    head's low pass unsigned; all zero for a beat that only ends a row)."""
    return [0] * lanes() if zero else nibbles(word, not lo)


def mpick(mword: int, msel: int, head: bool, m_row: int) -> tuple[int, int]:
    """Golden of ``l4_mpick``: the mantissas of a code beat's two groups."""
    if head:
        return m_row, m_row
    return (mword >> (32 * msel)) & 0xFFFF, (mword >> (32 * msel + 16)) & 0xFFFF


def delay(seq: list[Any], d: int) -> list[Any]:
    """Golden of ``l4_delay``: the input of cycle ``t`` is the output of cycle ``t + d``
    (``None``: no valid item)."""
    return [None] * d + list(seq)


def gscale(g0: int, g1: int, m0: int, m1: int, shift: bool) -> int:
    """Golden of ``l4_gscale``: ``(g0 m0 + g1 m1) * 16`` in the head's high pass, else
    ``g0 m0 + g1 m1`` (exact)."""
    s = g0 * m0 + g1 * m1
    return s << P["HI_SHIFT"] if shift else s


def acc_rows(beats: list[tuple[bool, bool, int]], acc_w: int) -> list[int]:
    """Golden of ``l4_acc``: per row (``first`` .. ``last``) the sum of its values in an
    ``acc_w``-bit two's complement accumulator."""
    out, acc = [], 0
    for first, last, v in beats:
        acc = sext((v if first else acc + v), acc_w)
        if last:
            out.append(acc)
    return out


def demux(words: list[int]) -> tuple[list[int], list[int]]:
    """Golden of ``l4_demux`` (U2): the header and ``ceil(n / 32)`` code words to the
    activation stream, the rest to the weight stream; a frame that ends inside its
    activation part (no weight words) gives the weight stream one zero word, so the run it
    starts ends (S1)."""
    n = (words[0] >> 64) & mask(32)
    nx = 1 + -(-n // (P["BEAT_W"] // 8))
    if len(words) <= nx:
        return words, [0]
    return words[:nx], words[nx:]
