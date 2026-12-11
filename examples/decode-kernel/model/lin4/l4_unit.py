"""Golden model of hw/rtl/l4_unit.sv (the lane group behind the harness adapter) and its
stream-harness job builder (contract 2.2, 8).

A job is one activation frame (S8) followed by one port's weight stream (S10) for one
matrix: the first rows of port ``port``'s stripe of a matrix of ``rows`` rows at a kernel
row shape (``shape``), packed by the kernel packer's row writers (``dk_vendor``), with
padding rows where ``P`` does not divide ``rows``. Knobs of a point:

- ``shape``: a key of ``SHAPES`` (toy-B, toy-D and l1b matrices);
- ``rows`` (default 2 P + 1), ``port`` (default 0), ``nports`` (default the shape's P),
  ``layer`` (default 1);
- ``data``: ``export`` (the kernel's RTN export of N(0, 1/d_in) rows, ``dk_emu``'s
  ``quant_block`` / ``quant_row8``), ``random`` (uniform codes, mantissas, exponents),
  ``extreme_neg`` / ``extreme_pos`` (every code -8, or -128 in the head, every mantissa
  65,535, every operand +255 or -255: the accumulator bound of ``test_dk_bounds.py``),
  ``lo_neg`` / ``lo_pos`` (head rows of code 127 = 16 * 7 + 15: the low pass at 15 x
  +-255);
- ``a4`` (4-bit activation codes), ``seed``;
- ``count``: ``on`` (default: the run declares its rows, U4), ``off`` (w_last alone),
  ``long`` (one row more declared than the stripe holds: flagged ``cnt_err``), ``short``
  (one row fewer: the run ends by count, flagged ``cnt_err``, and drops the frame's last
  row, REVISED K1) or ``zero`` (no row declared: one flagged word, the frame dropped);
- ``bad``: ``row_magic``, ``row_index``, ``x_magic``, ``cut``, ``layer`` (the run's layer
  differs from the rows'), ``din`` (a vector twice as long as the rows' d_in), ``no_w``
  (a frame with no weight words) or ``x_hdr`` (the activation header alone): a defect
  planted to exercise the row word's flags; ``site_hi`` (the vector's 16-bit site with
  the right low byte and a nonzero high byte: ``x_err``, a review);
- ``wlen``: the weight frame cut to its first ``wlen`` words (with ``count = zero``, a
  two-word frame of which the run of no rows takes one and drops one);
- ``kernel`` (``toyB`` / ``toyD``) with ``matrix``, ``layer``, ``port``: the kernel
  emulator's own tensors and forward-pass vectors (``model/kernel_frames.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.harness.stream.model.job import StreamJob

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dk_vendor as V  # noqa: E402
import l4  # noqa: E402

#: shape -> (matrix, d_in, P, L): the kernel's matrices (K 3.6; dk_config.matrices)
SHAPES: dict[str, tuple[str, int, int, int]] = {
    "toyB_qkv": ("qkv", 64, 2, 2), "toyB_o": ("o", 64, 2, 2), "toyB_gu": ("gu", 64, 2, 2),
    "toyB_down": ("down", 128, 2, 2), "toyB_head": ("head", 64, 2, 2),
    "toyD_qkv": ("qkv", 512, 3, 2), "toyD_o": ("o", 512, 3, 2), "toyD_gu": ("gu", 512, 3, 2),
    "toyD_down": ("down", 1024, 3, 2), "toyD_head": ("head", 512, 3, 2),
    "l1b_qkv": ("qkv", 2048, 24, 16), "l1b_o": ("o", 2048, 24, 16),
    "l1b_gu": ("gu", 2048, 24, 16), "l1b_down": ("down", 8192, 24, 16),
    "l1b_head": ("head", 2048, 24, 16),
}


def make_matrix(name: str, d_in: int, rows: int, layer: int, layers: int, data: str,
                rng: np.random.Generator) -> l4.Matrix:
    """A matrix of the kernel's export format at one shape."""
    G = l4.P["GROUP"]
    mat = l4.Matrix(name=name, layer=layer if name != "head" else layers, d_in=d_in,
                    rows=rows, layers=layers)
    if name == "head":
        if data == "export":
            codes, m, e = V.quant_row8(rng.standard_normal((rows, d_in)) / np.sqrt(d_in))
        elif data == "random":
            codes = rng.integers(-128, 128, (rows, d_in)).astype(np.int8)
            m = rng.integers(0, 1 << 16, rows).astype(np.uint16)
            e = rng.integers(-128, 128, rows).astype(np.int8)
        else:
            top = 127 if data.startswith("lo_") else -128   # 127 = 16 * 7 + 15: lo = 15
            codes = np.full((rows, d_in), top, dtype=np.int8)
            m = np.full(rows, 65535, dtype=np.uint16)
            e = np.full(rows, 7, dtype=np.int8)
        mat.hi = (codes.astype(np.int16) >> 4).astype(np.int8)      # dk_emu (C2)
        mat.lo = (codes.astype(np.int16) & 15).astype(np.uint8)
        mat.m, mat.e = m, e
        return mat
    if data == "export":
        w, m, e = V.quant_block(rng.standard_normal((rows, d_in)) / np.sqrt(d_in), G)
    elif data == "random":
        w = rng.integers(-8, 8, (rows, d_in)).astype(np.int8)
        m = rng.integers(0, 1 << 16, (rows, d_in // G)).astype(np.uint16)
        e = rng.integers(-128, 128, rows).astype(np.int8)
    else:
        w = np.full((rows, d_in), -8, dtype=np.int8)
        m = np.full((rows, d_in // G), 65535, dtype=np.uint16)
        e = np.full(rows, 3, dtype=np.int8)
    mat.w, mat.m, mat.e = w, m, e
    return mat


def make_x(d_in: int, site: int, data: str, a4: bool, rng: np.random.Generator,
           bad: str | None = None) -> list[int]:
    """An activation frame (S8) of ``d_in`` codes."""
    top = 15 if a4 else 255
    if data in ("extreme_neg", "lo_pos"):
        codes, z = np.full(d_in, top), 0                  # xd = +top
    elif data in ("extreme_pos", "lo_neg"):
        codes, z = np.zeros(d_in, dtype=np.int64), top    # xd = -top
    else:
        codes, z = rng.integers(0, top + 1, d_in), int(rng.integers(0, top + 1))
    magic = 0x58510002 if bad == "x_magic" else l4.MAGIC_X
    return l4.xq_words(codes, z, site=site, a4=a4, s_x_bits=0x3E800000, magic=magic)


def frame(point: dict[str, Any]) -> tuple[list[int], list[int], l4.RunCfg]:
    """``(activation words, weight words, run configuration)`` of a point."""
    if point.get("kernel"):
        import kernel_frames

        return kernel_frames.frame(point)
    name, d_in, nports, layers = SHAPES[point.get("shape", "toyB_qkv")]
    nports = int(point.get("nports", nports))
    port = int(point.get("port", 0))
    rows = int(point.get("rows", 2 * nports + 1))
    data = point.get("data", "export")
    bad = point.get("bad")
    rng = np.random.default_rng([int(point.get("seed", 0)), d_in, rows, port])
    mat = make_matrix(name, d_in, rows, int(point.get("layer", 1)), layers, data, rng)
    xw = make_x(2 * d_in if bad == "din" else d_in, V.C.MATRIX[name], data,
                bool(point.get("a4", 0)), rng, bad)
    ww = l4.words_of(l4.port_stream(mat, port, nports))
    if bad in ("row_magic", "row_index") and len(ww) > 1:
        k = l4.row_length(l4.parse_header(ww[0]))        # the second row's header
        if k < len(ww):
            ww[k] ^= (1 << 80) if bad == "row_magic" else 1
    if bad == "cut":
        ww = ww[:-2]
    if bad in ("no_w", "x_hdr"):
        ww = []
    if bad == "x_hdr":
        xw = xw[:1]
    if bad == "site_hi":                             # site + 256: right low byte (a review)
        xw[0] |= 1 << (48 + l4.P["SITE_W"])
    if point.get("wlen") is not None:                # the weight frame cut to wlen words
        ww = ww[:int(point["wlen"])]
    count = point.get("count", "on")
    stripe = len(range(port, -(-rows // nports) * nports, nports))
    declared = {"off": None, "long": stripe + 1, "short": stripe - 1, "zero": 0}.get(
        count, stripe)
    layer = mat.layer + (1 if bad == "layer" else 0)
    return xw, ww, l4.RunCfg(port=port, nports=nports, layer=layer, rows=declared)


def engine_frames(shape: str, rows: int, seed: int = 0, data: str = "export",
                  nports: int | None = None, layer: int = 1) -> dict[str, Any]:
    """One matrix at a kernel shape striped over every port (the whole engine's RUN): the
    activation frame, each port's weight frame, the run's layer and rows a port, and the
    exact accumulation of every row by the vendored arithmetic (``want``: ``lin_acc`` for
    block rows, ``m_row (16 hi + lo) . x`` for the head, as ``dk_emu`` computes them)."""
    name, d_in, P_, layers = SHAPES[shape]
    nports = nports or P_
    rng = np.random.default_rng([seed, d_in, rows, nports])
    mat = make_matrix(name, d_in, rows, layer, layers, data, rng)
    xw = make_x(d_in, V.C.MATRIX[name], data, False, rng)
    xd = l4.parse_x(xw)["xd"]
    if name == "head":
        w = 16 * mat.hi.astype(np.int64) + mat.lo.astype(np.int64)
        want = mat.m.astype(np.int64) * (w @ xd)
    else:
        want = V.lin_acc(mat.w, mat.m, xd, l4.P["GROUP"])
    ports = [l4.words_of(l4.port_stream(mat, k, nports)) for k in range(nports)]
    return {"xw": xw, "ports": ports, "layer": mat.layer, "P": nports,
            "stripe": l4.rows_on_port(rows, nports), "rows": rows,
            "want": [int(v) for v in want]}


def cfg_user(cfg: l4.RunCfg) -> int:
    """``cfg_user`` of a run (contract 2.2): ``{rows_en, rows, layer, nports, port}``."""
    pw, lw, rw = l4.P["PORT_W"], l4.P["LAYER_W"], l4.P["ROWS_W"]
    on = cfg.rows is not None
    return (cfg.port | (cfg.nports << pw) | (cfg.layer << 2 * pw) |
            ((cfg.rows if on else 0) << (2 * pw + lw)) | (int(on) << (2 * pw + lw + rw)))


def decode_cfg(word: int) -> l4.RunCfg:
    """The run configuration a ``cfg_user`` word holds."""
    pw, lw, rw = l4.P["PORT_W"], l4.P["LAYER_W"], l4.P["ROWS_W"]
    on = (word >> (2 * pw + lw + rw)) & 1
    return l4.RunCfg(port=word & l4.mask(pw), nports=(word >> pw) & l4.mask(pw),
                     layer=(word >> 2 * pw) & l4.mask(lw),
                     rows=((word >> (2 * pw + lw)) & l4.mask(rw)) if on else None)


def run(words: list[int], p: dict[str, Any], cfg_user: int = 0) -> list[int]:
    """The output frame for one input frame: the lane group's row words (``l4.lane_rows``)
    after the demux (U2); ``cfg_user`` holds the run's configuration."""
    xw, ww = l4.demux(words)
    return [w for w, _ in l4.lane_rows(xw, ww, decode_cfg(cfg_user))]


def job(point: dict[str, Any], p: dict[str, Any]) -> StreamJob:
    """The harness job at one point (module docstring)."""
    xw, ww, rc = frame(point)
    cfg = cfg_user(rc)
    words = xw + ww
    knobs = {k: v for k, v in point.items()}
    return StreamJob(unit="l4_unit", words=words, cfg_user=cfg,
                     expected=run(words, p, cfg), point=knobs)
