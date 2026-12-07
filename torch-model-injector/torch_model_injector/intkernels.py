"""Fast exact integer kernels for the fixed-point path.

Two pieces, both exact by construction (integer arithmetic end to end, no float rounding):

``int8_matmul(a, b)``
    ``a @ b.T`` for int8 operands, as int64. On CUDA it runs on the int8 tensor cores
    (``torch._int_mm``, int32 accumulation); the inner dimension is split so no int32
    partial sum can overflow (``|a·b| <= 128**2``, so up to 131,071 terms per chunk) and
    the chunks are summed in int64. On the CPU it is a float64 matmul, exact while every
    sum stays below 2**53.

    ``torch._int_mm`` pitfalls, handled here rather than by callers: it refuses 16 rows or
    fewer, and cuBLASLt rejects many shapes that pass its checks with
    ``CUBLAS_STATUS_NOT_SUPPORTED`` (on the A6000, torch 2.14: rows 17 and 24; (rows, inner,
    outputs) = (40, 8, 32), (2048, 104, 944), (944, 72, 4096), ...; a sweep found no failure
    once every dimension is a multiple of 32). So every dimension is zero-padded to a
    multiple of 32 (rows at least 32); zero padding does not change an integer sum. The
    second operand must be column-major for speed (3x on the A6000): pass ``b`` as
    ``(N, K)`` row-major, its transpose is the column-major ``(K, N)``.

``ResidualTable`` and ``table_matmul(qx, w, plan)``
    The lookup-table execution of an arithmetic cell ``T[a, b]`` over all operand pairs of
    at most 8 bits, without gathering one table entry per multiply-accumulate. Write
    ``T = a·b + E`` (``E`` the cell's error table). Then

        sum_i T[x_i, w_i] = sum_i x_i·w_i  +  sum_v sum_i [x_i = v] · E[v, w_i]

    The first term is one exact int8 matmul. The second is, for every activation value
    ``v`` whose error row is not all zero, a 0/1 (or, for a table odd in ``a``, a
    -1/0/+1 over ``|x_i| = v``) indicator matrix times the gathered row ``E[v, w]``, also
    an int8 matmul once ``E`` is split into signed base-256 digits. Values that never occur
    in the batch are skipped. Every term is an integer sum computed exactly, so the result
    equals the gather path entry for entry; the cost is a few hundred tensor-core matmuls
    instead of rows x inputs x outputs table reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

INT32_SAFE_TERMS = (2**31 - 1) // (128 * 128)  # int8 products per int32 partial sum
F64_EXACT = 2**53
_ALIGN = 32  # torch._int_mm / cuBLASLt: every dimension a multiple of this (see above)


def _pad_to(t: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    extra = size - t.shape[dim]
    if extra <= 0:
        return t
    pad = [0, 0] * (t.dim() - 1 - dim) + [0, extra]
    return torch.nn.functional.pad(t, pad)


def _align(n: int) -> int:
    return max(_ALIGN, -(-n // _ALIGN) * _ALIGN)


def int_mm_available(device: torch.device) -> bool:
    return device.type == "cuda" and hasattr(torch, "_int_mm")


def int8_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b.T`` exactly, as int64 ``(M, N)``; ``a`` ``(M, K)``, ``b`` ``(N, K)``, both
    holding integers in [-128, 127] (any dtype; converted to int8)."""
    m, k = a.shape
    n = b.shape[0]
    if b.shape[1] != k:
        raise ValueError(f"inner dimensions differ: {tuple(a.shape)} @ {tuple(b.shape)}.T")
    if m == 0 or n == 0:
        return torch.zeros(m, n, dtype=torch.int64, device=a.device)
    if not int_mm_available(a.device):
        if k * 128 * 128 >= F64_EXACT:
            raise ValueError(f"inner dimension {k} too long for an exact float64 matmul")
        return (a.double() @ b.double().T).round_().long()
    a8 = a if a.dtype == torch.int8 else a.to(torch.int8)
    b8 = b if b.dtype == torch.int8 else b.to(torch.int8)
    a8 = _pad_to(a8, 0, _align(m))
    b8 = _pad_to(b8, 0, _align(n))
    out: torch.Tensor | None = None
    for lo in range(0, k, INT32_SAFE_TERMS):
        hi = min(k, lo + INT32_SAFE_TERMS)
        kk = _align(hi - lo)
        aa = _pad_to(a8[:, lo:hi], 1, kk).contiguous()
        bb = _pad_to(b8[:, lo:hi], 1, kk).contiguous()
        part = torch._int_mm(aa, bb.T)  # bb.T: column-major (K, N), the fast layout
        out = part.long() if out is None else out + part.long()
    assert out is not None
    return out[:m, :n]


def _int8_matmul_i32(a8: torch.Tensor, b8: torch.Tensor) -> torch.Tensor:
    """``a8 @ b8.T`` (int8, inner dim within ``INT32_SAFE_TERMS``) as int32 on CUDA or
    int64 on the CPU; no chunking (the caller bounds the sums)."""
    if not int_mm_available(a8.device):
        return (a8.double() @ b8.double().T).round_().long()
    m, n = a8.shape[0], b8.shape[0]
    kk = _align(a8.shape[1])
    aa = _pad_to(_pad_to(a8, 0, _align(m)), 1, kk).contiguous()
    bb = _pad_to(_pad_to(b8, 0, _align(n)), 1, kk).contiguous()
    return torch._int_mm(aa, bb.T)[:m, :n]


@dataclass
class ResidualTable:
    """A cell table prepared for ``table_matmul``: the error ``E = T - a·b`` split into
    signed base-256 digits, and the activation values whose error row is non-zero."""

    qa: int
    qb: int
    odd: bool  # E[-a, b] == -E[a, b]: one indicator per magnitude, signed
    values: list[int]  # activation values (magnitudes when odd) with a non-zero error row
    digits: np.ndarray  # (n_digits, 2 qa + 1, 2 qb + 1) int8: E = sum_d digits[d] * 256**d
    max_abs_error: int

    @property
    def n_digits(self) -> int:
        return int(self.digits.shape[0])

    def describe(self) -> dict[str, object]:
        return {
            "error_rows": len(self.values),
            "odd_in_a": self.odd,
            "error_digits": self.n_digits,
            "max_abs_error": self.max_abs_error,
        }


def residual_table(table: np.ndarray, qa: int, qb: int) -> ResidualTable:
    """Prepare ``table[a + qa, b + qb]`` (int64) for ``table_matmul``."""
    a = np.arange(-qa, qa + 1, dtype=np.int64)[:, None]
    b = np.arange(-qb, qb + 1, dtype=np.int64)[None, :]
    err = np.asarray(table, dtype=np.int64) - a * b
    odd = bool(np.array_equal(err[::-1], -err))
    nonzero = np.flatnonzero(np.any(err != 0, axis=1)) - qa
    values = sorted({int(abs(v)) for v in nonzero}) if odd else [int(v) for v in nonzero]
    digits = []
    rest = err.copy()
    while np.any(rest != 0):
        d = ((rest + 128) % 256) - 128  # signed digit in [-128, 127]
        digits.append(d.astype(np.int8))
        rest = (rest - d) // 256
        if len(digits) > 5:
            raise ValueError("cell error table too large for the residual path (> 2**40)")
    stack = np.stack(digits) if digits else np.zeros((0,) + err.shape, dtype=np.int8)
    return ResidualTable(qa, qb, odd, values, stack, int(np.abs(err).max()))


def embedding_tables(plan: ResidualTable, device: torch.device) -> torch.Tensor:
    """The plan's digits as ``(2 qa + 1, 2 qb + 1, n_digits)`` int8 on ``device``: entry
    ``[a + qa]`` is the embedding table that maps a weight index to its error digits."""
    return torch.from_numpy(np.ascontiguousarray(plan.digits.transpose(1, 2, 0))).to(device)


def _gather_digits(emb_v: torch.Tensor, widx: torch.Tensor) -> torch.Tensor:
    """``(n_digits * O, c)`` int8: digit ``d`` of ``E[v, w]`` for the weight indices ``widx``
    ``(O, c)`` (int32), digits stacked along the output dimension."""
    nd = emb_v.shape[1]
    try:
        g = torch.nn.functional.embedding(widx, emb_v)  # (O, c, nd); int32 indices: fast
    except RuntimeError:  # pragma: no cover - a backend without integer embedding
        g = emb_v[widx.long()]
    return g.permute(2, 0, 1).reshape(nd * widx.shape[0], widx.shape[1])


def table_matmul(
    qx: torch.Tensor,
    w8: torch.Tensor,
    plan: ResidualTable,
    *,
    emb: torch.Tensor | None = None,
    widx: torch.Tensor | None = None,
    restrict: float = 0.5,
) -> torch.Tensor:
    """``sum_i T[qx[m, i], w8[o, i]]`` exactly, int64 ``(M, O)``.

    ``qx`` integer-valued ``(M, I)`` (within ±qa), ``w8`` int8 ``(O, I)`` (within ±qb).
    ``emb`` (``embedding_tables(plan, device)``) and ``widx`` (``w8 + qb`` as int32) may be
    passed in to reuse them across calls. For each value ``v`` the indicator matmul runs
    only over the rows and the input columns where ``v`` occurs when they are at most a
    ``restrict`` fraction of all (activation outliers sit in few rows and channels), so
    rare large values cost little; skipping all-zero rows and columns does not change a sum.
    """
    m, n_in = qx.shape
    if n_in > INT32_SAFE_TERMS:
        raise ValueError(f"inner dimension {n_in} exceeds {INT32_SAFE_TERMS}")
    x8 = qx if qx.dtype == torch.int8 else qx.to(torch.int8)
    acc = int8_matmul(x8, w8)
    if not plan.values or plan.n_digits == 0 or m == 0:
        return acc
    dev = qx.device
    if emb is None:
        emb = embedding_tables(plan, dev)
    if widx is None:
        widx = (w8.to(torch.int32) + plan.qb).contiguous()
    o, nd = w8.shape[0], plan.n_digits
    # Where each value occurs: counts per (row, value) and per (column, value), one pass.
    key = (x8.abs() if plan.odd else x8.to(torch.int16) + plan.qa).long()
    nv = plan.qa + 1 if plan.odd else 2 * plan.qa + 1
    r_at = torch.arange(m, device=dev).unsqueeze(1) * nv
    c_at = torch.arange(n_in, device=dev).unsqueeze(0) * nv
    rows_hit = torch.bincount((key + r_at).flatten(), minlength=m * nv).view(m, nv) > 0
    cols_hit = torch.bincount((key + c_at).flatten(), minlength=n_in * nv).view(n_in, nv) > 0
    rows_hit, cols_hit = rows_hit.cpu().numpy(), cols_hit.cpu().numpy()
    part = torch.zeros(
        m, nd * o, dtype=torch.int32 if dev.type == "cuda" else torch.int64, device=dev
    )  # |sum| <= I * 128 per digit: int32 is exact
    for v in plan.values:
        col = v if plan.odd else v + plan.qa
        rows = np.flatnonzero(rows_hit[:, col])
        if rows.size == 0:
            continue
        cols = np.flatnonzero(cols_hit[:, col])
        sub_r = rows.size <= restrict * m
        sub_c = cols.size <= restrict * n_in
        xs = x8
        if sub_r:
            r_t = torch.from_numpy(rows).to(dev)
            xs = xs[r_t]
        wv = widx
        if sub_c:
            c_t = torch.from_numpy(cols).to(dev)
            xs = xs[:, c_t]
            wv = widx[:, c_t]
        if plan.odd:
            ind = (xs == v).to(torch.int8) - (xs == -v).to(torch.int8)
        else:
            ind = (xs == v).to(torch.int8)
        p = _int8_matmul_i32(ind, _gather_digits(emb[v + plan.qa], wv))
        if sub_r:
            part.index_add_(0, r_t, p.to(part.dtype))
        else:
            part += p
    part = part.long()
    for d in range(nd):
        acc = acc + part[:, d * o : (d + 1) * o] * (256**d)
    return acc


def int16_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b.T`` exactly for operands in [-32768, 32767], int64, as four int8 matmuls.

    Each operand is split as ``x = 256 h + l + 128`` with ``h = x >> 8`` and
    ``l = (x & 255) - 128``, both int8; then ``x·y`` expands into the four int8 products
    plus row-sum terms. On CUDA this runs on the int8 tensor cores (``int8_matmul``), far
    faster than the float64 matmul a GPU with few float64 units offers."""

    def split(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.to(torch.int32)
        return (t >> 8).to(torch.int8), ((t & 255) - 128).to(torch.int8)

    ah, al = split(a)
    bh, bl = split(b)
    rs = lambda t: t.to(torch.int64).sum(1)  # noqa: E731
    out = (int8_matmul(ah, bh) << 16) + ((int8_matmul(ah, bl) + int8_matmul(al, bh)) << 8)
    out += int8_matmul(al, bl)
    out += 128 * 256 * (rs(ah)[:, None] + rs(bh)[None, :])
    out += 128 * (rs(al)[:, None] + rs(bl)[None, :])
    return out + 128 * 128 * a.shape[1]


def key_table_matmul(kx: torch.Tensor, kw: torch.Tensor, table: np.ndarray) -> torch.Tensor:
    """``sum_i table[kx[m, i], kw[o, i]]`` exactly, int64 ``(M, O)``: the correction term of
    a cell that is ``a·b + E[key(a), key(b)]`` (``netlist.Correction``), with ``kx`` and
    ``kw`` the operands' keys (integers in ``[0, rows)`` and ``[0, cols)``).

    As in :func:`table_matmul`, for every key value ``u`` of the activations whose row of
    ``E`` is not all zero, a 0/1 indicator matrix times the gathered row ``E[u, kw]`` in
    signed base-256 digits, each an int8 matmul with int32 sums."""
    m, n_in = kx.shape
    if n_in > INT32_SAFE_TERMS:
        raise ValueError(f"inner dimension {n_in} exceeds {INT32_SAFE_TERMS}")
    dev = kx.device
    o = kw.shape[0]
    err = np.asarray(table, dtype=np.int64)
    digits = []
    rest = err.copy()
    while np.any(rest != 0):
        d = ((rest + 128) % 256) - 128
        digits.append(d.astype(np.int8))
        rest = (rest - d) // 256
        if len(digits) > 5:
            raise ValueError("correction table too large (> 2**40)")
    acc = torch.zeros(m, o, dtype=torch.int64, device=dev)
    if not digits or m == 0:
        return acc
    nd = len(digits)
    emb = torch.from_numpy(np.ascontiguousarray(np.stack(digits).transpose(1, 2, 0))).to(dev)
    kw32 = kw.to(torch.int32).contiguous()
    present = torch.bincount(kx.flatten(), minlength=err.shape[0]).cpu().numpy() > 0
    part = torch.zeros(
        m, nd * o, dtype=torch.int32 if dev.type == "cuda" else torch.int64, device=dev
    )
    for u in np.flatnonzero(np.any(err != 0, axis=1) & present[: err.shape[0]]):
        ind = (kx == int(u)).to(torch.int8)
        part += _int8_matmul_i32(ind, _gather_digits(emb[int(u)], kw32)).to(part.dtype)
    part = part.long()
    for d in range(nd):
        acc = acc + part[:, d * o : (d + 1) * o] * (256**d)
    return acc


__all__ = [
    "INT32_SAFE_TERMS",
    "ResidualTable",
    "embedding_tables",
    "int8_matmul",
    "int16_matmul",
    "int_mm_available",
    "key_table_matmul",
    "residual_table",
    "table_matmul",
]
