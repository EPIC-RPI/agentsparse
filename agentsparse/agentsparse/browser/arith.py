"""The arithmetic view of a module that computes on bit columns: the column profile of its
result (from the gate netlist) and, when the study ships a cell twin for it, the error map
of every operand pair.

Detection is by structure or by a sidecar, never by the module's name: the module is
combinational (no register, memory or child), has one or two data inputs of at most
``MAX_IN_BITS`` bits in all, and a result of at least four bits; or a cell sidecar of the
study (``name = ...`` with its ``.sv`` generated from, or its ``source`` naming, the
module's file) maps to it.

**Column profile.** For every bit of a chosen word: the gates of its full cone, its depth,
how many of its gates each operator of the operator view contributes (each gate keeps its
operator's ``src``), and which source bits it depends on. It is a table of numbers drawn
as a heat map, bit ``n-1`` on the left as a column of a multiplier array is written.

**Error map.** The twin named by the sidecar (bound to the page's parameters when the
sidecar has settable ones) is evaluated on every operand pair with the harness's own
``cells.product_table``; the page draws ``twin(a, b) - a op b`` as an image. The same
pairs are evaluated on the operator netlist, and the map is shown only when the two agree
everywhere; otherwise the disagreement is the figure's message.
"""

from __future__ import annotations

import math
import re
import struct
import tomllib
import zlib
from base64 import b64encode
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from . import logic

MAX_IN_BITS = 16  # operand bits in all, for an exhaustive map
MAX_PROFILE_NETS = 3


@dataclass
class ErrMap:
    cell: str  # the cell as bound (``mul_or_sm_kc[K=4,CORR=1]``)
    sidecar: str  # its path in the study
    twin: str
    a: str
    b: str
    y: str
    a_range: tuple[int, int]
    b_range: tuple[int, int]
    png: str = ""  # data URI
    stats: dict[str, Any] = field(default_factory=dict)
    agrees: bool = True
    note: str = ""  # a disagreement, or why there is no map
    tried: list[str] = field(default_factory=list)


@dataclass
class ArithView:
    module: str
    why: str  # how it was detected
    profiles: list[dict[str, Any]] = field(default_factory=list)
    svgs: dict[str, str] = field(default_factory=dict)  # net -> heat map
    errmap: ErrMap | None = None


def detect(mod: logic.Module, sidecars: list[Path]) -> str:
    """Why ``mod`` is arithmetic on bit columns, or "" when it is not."""
    if sidecars:
        return "a cell sidecar maps to this module: " + ", ".join(p.name for p in sidecars)
    if any(c.kind in ("ff", "latch", "mem", "inst") for c in mod.cells):
        return ""
    ins = [p for p in mod.ports if p.direction == "input"]
    outs = [p for p in mod.ports if p.direction == "output"]
    nbits = sum(len(p.bits) for p in ins)
    arith = any(c.type in ("$add", "$sub", "$mul", "$neg") for c in mod.cells)
    if 1 <= len(ins) <= 2 and nbits <= MAX_IN_BITS and outs and max(
            len(p.bits) for p in outs) >= 4 and arith:
        return (f"combinational, {len(ins)} input(s) of {nbits} bits in all, arithmetic "
                "cells")
    return ""


def sidecars_for(root: Path | None, module: str) -> list[Path]:
    """Cell sidecars of the study that map to ``module`` (the evidence page's rule)."""
    if root is None:
        return []
    from . import evidence

    names = {name for name, (target, _) in evidence.sidecar_aliases(root, {module}).items()
             if target == module}
    from agentsparse.harness.cells import sidecars

    out = [toml for toml, meta in sidecars(root) if meta["name"] in names]
    # settable parameters first: they can be bound to the page's point
    return sorted(out, key=lambda p: (not _has_params(p), str(p)))


def _has_params(p: Path) -> bool:
    try:
        return bool(tomllib.loads(p.read_text()).get("params"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return False


# ── the error map ───────────────────────────────────────────────────────────────────────


def _ports(mod: logic.Module) -> tuple[logic.Port, logic.Port, logic.Port] | None:
    ins = [p for p in mod.ports if p.direction == "input"]
    outs = [p for p in mod.ports if p.direction == "output"]
    by = {p.name: p for p in mod.ports}
    if all(k in by for k in ("a", "b", "y")):
        return by["a"], by["b"], by["y"]
    if len(ins) == 2 and len(outs) == 1:
        return ins[0], ins[1], outs[0]
    return None


def netlist_table(mod: logic.Module, a_vals: np.ndarray, b_vals: np.ndarray, signed: bool
                  ) -> np.ndarray | None:
    """The module's result for every pair (``a`` major) from the operator netlist."""
    ports = _ports(mod)
    if ports is None:
        return None
    pa, pb, py = ports
    a = np.repeat(a_vals, b_vals.size)
    b = np.tile(b_vals, a_vals.size)
    vals = logic.new_values(mod, a.size)
    vals.set_word(pa.bits, a & ((1 << len(pa.bits)) - 1))
    vals.set_word(pb.bits, b & ((1 << len(pb.bits)) - 1))
    logic.evaluate(mod, vals)
    y = vals.word(py.bits)
    if y is None:
        return None
    y = np.asarray(y, dtype=np.int64)
    w = len(py.bits)
    if signed:
        y = np.where(y >= (1 << (w - 1)), y - (1 << w), y)
    return y.reshape(a_vals.size, b_vals.size)


def error_map(mod: logic.Module, sidecars: list[Path], point: dict[str, Any],
              root: Path) -> ErrMap | None:
    from agentsparse.harness import cells

    ports = _ports(mod)
    if ports is None or not sidecars:
        return None
    tried = []
    first: ErrMap | None = None
    loaded = []
    for path in sidecars:
        try:
            loaded.append((path, cells.load(path).bind(point)))
        except Exception as exc:  # the cell library says what is wrong
            tried.append(f"{path.relative_to(root)}: {exc}")
    # a cell whose settable parameters all come from the page's point first
    loaded.sort(key=lambda pc: (not all(pc[1].params_from.get(t, t) in point or t in point
                                        for t in pc[1].tunable), str(pc[0])))
    for path, cell in loaded:
        if cell.w_a + cell.w_b > MAX_IN_BITS:
            tried.append(f"{cell.label}: {cell.w_a}+{cell.w_b} operand bits, above "
                         f"{MAX_IN_BITS}")
            continue
        try:
            table = np.asarray(cells.product_table(cell), dtype=np.int64)
        except Exception as exc:
            tried.append(f"{cell.label}: the twin failed: {exc}")
            continue
        lo_a, hi_a = cell.input_range("a")
        lo_b, hi_b = cell.input_range("b")
        av = np.arange(lo_a, hi_a + 1, dtype=np.int64)
        bv = np.arange(lo_b, hi_b + 1, dtype=np.int64)
        net = netlist_table(mod, av, bv, cell.signed)
        exact = np.outer(av, bv) if cell.op == "mul" else av[:, None] + bv[None, :]
        err = table - exact
        em = ErrMap(cell.label, str(path.relative_to(root)), cell.twin_ref, ports[0].name,
                    ports[1].name, ports[2].name, (lo_a, hi_a), (lo_b, hi_b), tried=tried)
        if net is None or net.shape != table.shape:
            em.agrees, em.note = False, "the netlist could not be evaluated on every pair"
        else:
            bad = int(np.count_nonzero(net != table))
            if bad:
                em.agrees = False
                k = np.argwhere(net != table)[0]
                em.note = (f"the twin {cell.label} and the operator netlist disagree on "
                           f"{bad:,} of {table.size:,} pairs (first: {ports[0].name} = "
                           f"{av[k[0]]}, {ports[1].name} = {bv[k[1]]}: twin {table[k[0], k[1]]},"
                           f" netlist {net[k[0], k[1]]})")
        absx = np.abs(exact)
        nz = exact != 0
        em.stats = {"pairs": int(table.size), "error_rate": float(np.mean(err != 0)),
                    "med": float(np.mean(np.abs(err))), "wce": int(np.abs(err).max()),
                    "bias": float(np.mean(err)),
                    "mred": float(np.mean(np.abs(err[nz]) / absx[nz])) if nz.any() else 0.0,
                    "min": int(err.min()), "max": int(err.max())}
        em.png = png_uri(err)
        if em.agrees:
            return em
        first = first or em
        tried.append(f"{cell.label}: {em.note}")
    if first is not None:
        first.tried = tried
    return first


def png_uri(err: np.ndarray) -> str:
    """The error table as an RGBA PNG: zero transparent, a shortfall blue, an excess
    orange, opacity rising with log(1 + |e|)."""
    h, w = err.shape
    m = max(1, int(np.abs(err).max()))
    alpha = np.where(err == 0, 0, 70 + 185 * np.log1p(np.abs(err)) / math.log1p(m))
    neg = np.array([43, 108, 176], dtype=np.float64)
    pos = np.array([214, 99, 31], dtype=np.float64)
    rgb = np.where((err < 0)[..., None], neg, pos)
    img = np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.uint8)
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + b64encode(png).decode()


# ── the column profile, drawn ───────────────────────────────────────────────────────────


def heat_svg(prof: dict[str, Any], op_order: list[str]) -> str:
    """A profile as an SVG table: one column per bit (most significant on the left), rows
    for depth, gates, each operator's share and each source bit the bit depends on."""
    bits = prof["bits"]
    n = len(bits)
    cw, rh, lw, top = 22.0, 15.0, 210.0, 30.0
    ops_seen = [o for o in op_order if any(b["ops"].get(o) for b in bits)]
    ops_seen += sorted({o for b in bits for o in b["ops"] if o not in ops_seen})
    deps_all: list[str] = []
    for b in bits:
        for d in b["deps"]:
            if d not in deps_all:
                deps_all.append(d)
    deps_all.sort(key=_dep_key)
    every = bool(deps_all) and all(set(deps_all) <= set(b["deps"]) for b in bits
                                   if "const" not in b)
    if every:  # one line says it: every bit depends on every input bit
        deps_all = []
    rows = 2 + len(ops_seen) + (1 if deps_all or every else 0) + len(deps_all)
    width = lw + n * cw + 10
    height = top + rows * rh + 24
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" class="blk heat" viewBox="0 0 {width:.0f} '
           f'{height:.0f}" width="{width:.0f}" height="{height:.0f}" role="img" '
           f'aria-label="column profile of {escape(prof["net"])}">',
           f"<title>column profile of {escape(prof['net'])}</title>"]

    def x_of(i: int) -> float:
        return lw + (n - 1 - i) * cw

    for i in range(n):
        out.append(f'<text class="hx" x="{x_of(i) + cw / 2:.1f}" y="{top - 8:.1f}" '
                   f'text-anchor="middle">{i}</text>')
    out.append(f'<text class="hl" x="{lw - 6:.1f}" y="{top - 8:.1f}" text-anchor="end">'
               f'bit of {escape(prof["net"])}</text>')
    y = top
    gmax = max((b["gates"] for b in bits), default=1) or 1
    dmax = max((b["depth"] for b in bits), default=1) or 1
    for label, key, mx in (("depth (gates on the longest path)", "depth", dmax),
                           ("gates in the cone", "gates", gmax)):
        out.append(f'<text class="hl" x="{lw - 6:.1f}" y="{y + rh - 4:.1f}" '
                   f'text-anchor="end">{escape(label)}</text>')
        for i, b in enumerate(bits):
            v = b[key]
            hgt = (rh - 3) * v / mx
            out.append(f'<rect class="hbar" x="{x_of(i) + 3:.1f}" y="{y + rh - 1 - hgt:.1f}" '
                       f'width="{cw - 6:.1f}" height="{hgt:.1f}"/>')
            out.append(f'<text class="hv" x="{x_of(i) + cw / 2:.1f}" y="{y + rh - 4:.1f}" '
                       f'text-anchor="middle">{v}</text>')
        y += rh
    omax = max((b["ops"].get(o, 0) for b in bits for o in ops_seen), default=1) or 1
    for o in ops_seen:
        out.append(f'<text class="hl" x="{lw - 6:.1f}" y="{y + rh - 4:.1f}" '
                   f'text-anchor="end">{escape(_short(o))}<title>{escape(o)}</title></text>')
        for i, b in enumerate(bits):
            v = b["ops"].get(o, 0)
            if not v:
                continue
            op = 0.18 + 0.82 * math.log1p(v) / math.log1p(omax)
            out.append(f'<rect class="hcell" x="{x_of(i) + 1:.1f}" y="{y + 1:.1f}" '
                       f'width="{cw - 2:.1f}" height="{rh - 2:.1f}" fill-opacity="{op:.2f}"/>')
            out.append(f'<text class="hv{" on" if op > 0.55 else ""}" x="{x_of(i) + cw / 2:.1f}" '
                       f'y="{y + rh - 4:.1f}" text-anchor="middle">{v}</text>')
        y += rh
    if every:
        n_in = len({d for b in bits for d in b["deps"]})
        out.append(f'<text class="hl sec" x="{lw - 6:.1f}" y="{y + rh - 4:.1f}" '
                   f'text-anchor="end">depends on</text><text class="hl" x="{lw + 4:.1f}" '
                   f'y="{y + rh - 4:.1f}">every bit depends on all {n_in} input bits</text>')
        y += rh
    if deps_all:
        out.append(f'<text class="hl sec" x="{lw - 6:.1f}" y="{y + rh - 4:.1f}" '
                   'text-anchor="end">depends on</text>')
        y += rh
        for d in deps_all:
            out.append(f'<text class="hl" x="{lw - 6:.1f}" y="{y + rh - 4:.1f}" '
                       f'text-anchor="end">{escape(d)}</text>')
            for i, b in enumerate(bits):
                if d in b["deps"]:
                    out.append(f'<circle class="hdot" cx="{x_of(i) + cw / 2:.0f}" '
                               f'cy="{y + rh / 2:.0f}" r="3"/>')
            y += rh
    for i in range(n + 1):
        x = lw + i * cw
        out.append(f'<line class="hgrid" x1="{x:.1f}" y1="{top - 4:.1f}" x2="{x:.1f}" '
                   f'y2="{y:.1f}"/>')
    out.append("</svg>")
    return "".join(out)


def _dep_key(d: str) -> tuple:
    m = re.match(r"^(.*)\[(\d+)\]$", d)
    return (m.group(1), -int(m.group(2))) if m else (d, 0)


def _short(label: str) -> str:
    return label if len(label) <= 34 else label[:33] + "…"
