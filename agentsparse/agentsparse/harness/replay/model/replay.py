"""Golden model of the replay core, one function per RTL module.

The core computes, for one activation row ``x`` (``N`` signed ints) and ``M`` weight rows
``w`` (``M x N``), ``y[m] = sum_k cell(x[k], w[m, k])``. ``N`` is split into
``C = N / LANES`` chunks; chunk ``c`` of a row sits in one RAM word, element
``c * LANES + i`` in lane ``i`` (bits ``[i*W +: W]``).

**Accumulation, in the RTL's order.** The ``LANES`` products of a chunk are summed exactly
(the adder tree has ``SUM_W`` bits); the chunk sums are added in chunk order into an
``ACC_W``-bit accumulator, and every add saturates to ``[-2**(ACC_W-1), 2**(ACC_W-1) - 1]``
(:func:`accumulate`). At the default ``ACC_W`` (32, at least ``config.acc_exact_bits``) no
add can overflow and the RTL builds a plain adder, so the results are the exact sums; below
it the RTL builds the saturating add this model mirrors. Saturation happens at the same
point (after each chunk's add) and in the same order (chunk 0 first) here as in
``replay_reduce.sv``: a model that clamps once at the end is a different design.

**In the model's forward pass.** :func:`matvec` is this golden model in the injector's
``unit_model`` interface (bridge.md, "Unit golden model"); :func:`matvec_torch` is its fast
path. ``asp replay eval --unit agentsparse.harness.replay.model.replay:matvec`` runs it.

| RTL module | Golden function |
|---|---|
| ``replay_ctrl`` | :func:`schedule` (and :func:`job_cycles` for its timing) |
| ``replay_lanes`` | :func:`lane_products` |
| ``replay_reduce`` | :func:`reduce_chunks` |
| ``replay_core`` | :func:`replay_job` |

The RAMs are the harness library's ``asp_ram_sdp`` (golden model
``agentsparse/harness/lib/model/asp_ram_sdp.py::ram_trace``, re-exported here as
:func:`ram_trace` for the core's own models and tests).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from agentsparse.harness.lib.model.asp_ram_sdp import ram_trace as ram_trace

from . import config

Twin = Callable[[np.ndarray, np.ndarray], np.ndarray]


def chunks(n: int, lanes: int) -> int:
    """Chunks per row; ``n`` must be a whole number of chunks."""
    if n % lanes:
        raise ValueError(f"row length {n} is not a multiple of LANES = {lanes}")
    return n // lanes


def pack_words(rows: np.ndarray, lanes: int, w: int) -> list[int]:
    """RAM words for ``rows`` (``R x N`` signed ints), row major, one chunk per word."""
    rows = np.atleast_2d(np.asarray(rows, dtype=np.int64))
    c = chunks(rows.shape[1], lanes)
    mask = (1 << w) - 1
    words = []
    for r in rows:
        for k in range(c):
            word = 0
            for i, v in enumerate(r[k * lanes : (k + 1) * lanes]):
                word |= (int(v) & mask) << (i * w)
            words.append(word)
    return words


def schedule(rows: int, n_chunks: int) -> list[tuple[int, int, bool, bool, int]]:
    """``replay_ctrl``: the chunks a job issues, one per cycle, in order, as
    ``(act_addr, wt_addr, first, last, row)``: every chunk of weight row 0, then row 1, ..."""
    return [(c, r * n_chunks + c, c == 0, c == n_chunks - 1, r)
            for r in range(rows) for c in range(n_chunks)]


def lane_products(twin: Twin, act_chunk: np.ndarray, wt_chunk: np.ndarray) -> np.ndarray:
    """``replay_lanes``: the cell applied lane by lane to one activation and one weight
    chunk (``LANES`` values each); returns ``LANES`` results."""
    return np.asarray(twin(np.asarray(act_chunk), np.asarray(wt_chunk)), dtype=np.int64)


def accumulate(chunk_sums: np.ndarray, acc_w: int) -> tuple[np.ndarray, np.ndarray,
                                                              np.ndarray]:
    """``replay_reduce``'s accumulator over chunk sums (last axis, chunk 0 first): the first
    add starts from zero and every add saturates to ``acc_w`` signed bits. Returns the
    results, the number of saturating adds and the largest ``|accumulator|`` reached, each
    over the leading axes."""
    cs = np.asarray(chunk_sums, dtype=np.int64)
    lim = 1 << (int(acc_w) - 1)
    if cs.shape[-1] == 0:
        zero = np.zeros(cs.shape[:-1], dtype=np.int64)
        return zero, zero.copy(), zero.copy()
    if int(np.abs(cs).sum(axis=-1).max(initial=0)) < lim:  # no add can leave the range
        prefix = np.cumsum(cs, axis=-1)
        return prefix[..., -1], np.zeros(cs.shape[:-1], np.int64), np.abs(prefix).max(-1)
    acc = np.zeros(cs.shape[:-1], dtype=np.int64)
    sat = np.zeros(cs.shape[:-1], dtype=np.int64)
    hwm = np.zeros(cs.shape[:-1], dtype=np.int64)
    for k in range(cs.shape[-1]):
        t = acc + cs[..., k]
        over = (t < -lim) | (t >= lim)
        acc = np.clip(t, -lim, lim - 1)
        sat += over
        hwm = np.maximum(hwm, np.abs(acc))
    return acc, sat, hwm


def reduce_chunks(products: np.ndarray, acc_w: int) -> int:
    """``replay_reduce``: the lane products of every chunk of one weight row
    (``C x LANES``) summed per chunk exactly, then accumulated in chunk order with every add
    saturating to ``acc_w`` bits (:func:`accumulate`)."""
    sums = np.asarray(products, dtype=np.int64).sum(axis=-1)
    return int(accumulate(sums, acc_w)[0])


def replay_job(twin: Twin, x: np.ndarray, w: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """``replay_core``: results of one job, ``y[m]`` for every weight row ``m``."""
    lanes = int(p["LANES"])
    x = np.asarray(x, dtype=np.int64)
    w = np.atleast_2d(np.asarray(w, dtype=np.int64))
    c = chunks(x.size, lanes)
    out = np.zeros(w.shape[0], dtype=np.int64)
    for m in range(w.shape[0]):
        prods = np.stack([
            lane_products(twin, x[k * lanes : (k + 1) * lanes], w[m, k * lanes : (k + 1) * lanes])
            for k in range(c)
        ])
        out[m] = reduce_chunks(prods, int(p["ACC_W"]))
    return out


def replay(twin: Twin, xs: np.ndarray, w: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """Every job of a capture: ``S x M`` results (fast path, same numbers as
    :func:`replay_job`, which the tests check)."""
    xs = np.atleast_2d(np.asarray(xs, dtype=np.int64))
    w = np.atleast_2d(np.asarray(w, dtype=np.int64))
    lanes = int(p["LANES"])
    prods = np.asarray(twin(xs[:, None, :], w[None, :, :]), dtype=np.int64)
    c = chunks(xs.shape[1], lanes)
    sums = prods.reshape(xs.shape[0], w.shape[0], c, lanes).sum(axis=3)
    return accumulate(sums, int(p["ACC_W"]))[0]


def job_cycles(rows: int, n_chunks: int, cell_latency: int) -> int:
    """Cycles of one job from the cycle ``start`` is high to the cycle ``done`` is high.

    Start in cycle s; chunks issue in cycles s+1 .. s+R*C; the last chunk's row result is
    written at the end of cycle s+R*C+PIPE_FIXED+L, so ``done`` is high in the next cycle.
    """
    return rows * n_chunks + config.PIPE_FIXED + cell_latency + 1


def limits(p: dict[str, Any]) -> dict[str, int]:
    """Largest job the RAM sizes allow."""
    return {
        "max_chunks": 1 << int(p["ACT_AW"]),
        "max_rows": 1 << int(p["RES_AW"]),
        "max_weight_words": 1 << int(p["WT_AW"]),
    }


# ── the core as a unit in the model's forward pass (injector policy ``unit_model``) ────────

_CELLS: dict[str, Any] = {}


def _cell(name: str, params: dict[str, Any]) -> Any:
    """The cell ``name`` (library name or sidecar path) bound to ``params`` (cached)."""
    import json

    key = json.dumps([name, params], sort_keys=True)
    if key not in _CELLS:
        from agentsparse.harness import cells

        _CELLS[key] = cells.load(name, params or None)
    return _CELLS[key]


def matvec(x: np.ndarray, w: np.ndarray, LANES: int = 16, ACC_W: int = 32,  # noqa: N803
           CELL: str = "mul_exact", **cell_params: Any) -> dict[str, np.ndarray]:
    """The replay core as a unit golden model (``unit_model`` interface, bridge.md): every
    row of ``x`` (``rows x N`` quantized inputs) against every row of ``w`` (``M x N``
    quantized weights), products by ``CELL``'s twin at ``cell_params``, each chunk of
    ``LANES`` products summed exactly, chunk sums accumulated in order with every add
    saturating to ``ACC_W`` bits, as ``replay_reduce.sv`` does. The RAM sizes are not
    enforced: this is the core with ``ACT_AW`` large enough for the row (a row longer than
    ``2**ACT_AW`` chunks needs a wider ``ACT_AW`` in the RTL; the accumulation is the same).

    Returns ``out`` (``rows x M``), ``saturated`` (saturating adds per row), ``acc_hwm``
    (largest ``|accumulator|`` per row, exact) and ``acc_bound`` (per row, the largest
    ``sum |product|`` over its outputs: an upper bound on ``acc_hwm``)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.int64))
    w = np.atleast_2d(np.asarray(w, dtype=np.int64))
    lanes, acc_w = int(LANES), int(ACC_W)
    c = chunks(x.shape[1], lanes)
    cell = _cell(CELL, cell_params)
    rows = x.shape[0]
    out = np.zeros((rows, w.shape[0]), dtype=np.int64)
    sat = np.zeros(rows, dtype=np.int64)
    hwm = np.zeros(rows, dtype=np.int64)
    bound = np.zeros(rows, dtype=np.int64)
    for r in range(rows):  # one row at a time: memory stays M x N
        prods = np.asarray(cell.numerical(x[r][None, :], w), dtype=np.int64)
        sums = prods.reshape(w.shape[0], c, lanes).sum(axis=2)
        res, s, h = accumulate(sums, acc_w)
        out[r], sat[r], hwm[r] = res, s.sum(), h.max(initial=0)
        bound[r] = np.abs(prods).sum(axis=1).max(initial=0)
    return {"out": out, "saturated": sat, "acc_hwm": hwm, "acc_bound": bound}


def float_shortcut(cell: Any) -> bool:
    """Whether :func:`matvec_torch` may compute ``cell``'s products as one float matmul:
    only for a multiplier PROVEN exact (:func:`agentsparse.harness.cells.proven_exact`),
    never for its ``class`` label alone (an approximate cell labelled exact once took this
    path and its unit-in-the-loop numbers were exact ones)."""
    from agentsparse.harness import cells

    return cell.op == "mul" and cells.proven_exact(cell)


def matvec_torch(x: Any, w: Any, LANES: int = 16, ACC_W: int = 32,  # noqa: N803
                 CELL: str = "mul_exact", **cell_params: Any) -> dict[str, Any]:
    """:func:`matvec` on torch int64 tensors (the injector's fast path, checked against
    :func:`matvec` on sample rows every call). A cell proven exact
    (:func:`agentsparse.harness.cells.proven_exact`): one float64 matmul for the
    results and one for the bound (exact: every value is below 2**53); only rows whose
    bound reaches the accumulator range have their chunk sums formed (float32, exact below
    2**24) and accumulated in order. Other cells of at most 8x8 bits: the cell's product
    table gathered per block of rows. Returns ``out``, ``saturated`` and ``acc_bound``
    (``acc_hwm`` only from the NumPy model)."""
    import torch

    lanes, acc_w = int(LANES), int(ACC_W)
    lim = 1 << (acc_w - 1)
    rows, n = x.shape
    m = w.shape[0]
    c = chunks(n, lanes)
    cell = _cell(CELL, cell_params)
    dev = x.device
    exact = float_shortcut(cell)
    if exact:
        if config.sum_bits({"PW": cell.w_y, "LANES": lanes}) > 24:
            raise ValueError("matvec_torch: chunk sums wider than 24 bits are not exact in "
                             "float32; use the NumPy model (fast='numpy')")
        xf, wf = x.double(), w.double()
        out = (xf @ wf.T).round().long()
        bound = (xf.abs() @ wf.abs().T).round().long().max(dim=1).values
        todo = torch.nonzero(bound >= lim).flatten()
    else:
        table, lo_a, lo_b, n_b = _table(cell, dev)
        out = torch.zeros(rows, m, dtype=torch.long, device=dev)
        bound = torch.zeros(rows, dtype=torch.long, device=dev)
        todo = torch.arange(rows, device=dev)
    sat = torch.zeros(rows, dtype=torch.long, device=dev)
    block = max(1, (1 << 28) // max(1, m * c))  # chunk sums of a block: ~1 GiB of float32
    gather = max(1, (1 << 26) // max(1, m * n))  # gathered products: ~512 MiB of int64
    wv = w.view(m, c, lanes).float()
    for i in range(0, len(todo), block):
        idx = todo[i:i + block]
        if exact:
            sums = torch.einsum("rcl,ocl->roc", x[idx].view(-1, c, lanes).float(), wv).long()
        else:
            parts = []
            for j in range(0, len(idx), gather):
                sub = idx[j:j + gather]
                flat = (x[sub] - lo_a)[:, None, :] * n_b + (w - lo_b)[None, :, :]
                prods = table[flat]
                bound[sub] = prods.abs().sum(dim=2).max(dim=1).values
                parts.append(prods.view(len(sub), m, c, lanes).sum(dim=3))
            sums = torch.cat(parts)
        if not exact and int(bound[idx].max()) < lim:  # no add can leave the range
            out[idx] = sums.sum(dim=2)
            continue
        acc = torch.zeros(len(idx), m, dtype=torch.long, device=dev)
        nsat = torch.zeros(len(idx), dtype=torch.long, device=dev)
        for k in range(c):
            t = acc + sums[:, :, k]
            nsat += ((t < -lim) | (t >= lim)).sum(dim=1)
            acc = t.clamp(-lim, lim - 1)
        out[idx], sat[idx] = acc, nsat
    return {"out": out, "saturated": sat, "acc_bound": bound}


_TABLES: dict[tuple[int, str], Any] = {}


def _table(cell: Any, dev: Any) -> tuple[Any, int, int, int]:
    """The cell's product table on ``dev``, flattened (int64), the operand offsets and the
    row length of the table."""
    import torch

    from agentsparse.harness import cells

    key = (id(cell), str(dev))
    if key not in _TABLES:
        t = cells.product_table(cell)
        _TABLES[key] = (torch.from_numpy(t.reshape(-1)).to(dev), cell.input_range("a")[0],
                        cell.input_range("b")[0], int(t.shape[1]))
    return _TABLES[key]
