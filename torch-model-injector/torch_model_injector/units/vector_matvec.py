"""Golden model of a reference vector matrix-vector unit (an example for ``unit_model``).

The unit computes one output per weight row ``o`` for each input vector ``x``:

1. **Selection** (``K``): with ``0 < K < n_in`` it keeps the ``K`` inputs of largest
   magnitude and treats the others as zero (a unit that fetches only those weight
   columns). Ties among equal magnitudes keep the **lowest indices** (``TIE =
   "low_index"``, the only rule implemented; the injector's ``topk_activation`` with
   ``tie="low_index"`` selects the same set). ``K = 0`` keeps everything.
2. **Lanes** (``LANES``): input ``i`` is multiplied in lane ``i % LANES`` at step
   ``i // LANES`` (the input is padded with zeros to a whole number of steps), and each
   lane accumulates its products in its own accumulator, in step order.
3. **Accumulator** (``ACC_W`` bits, two's complement): every add is followed by the
   overflow rule, ``SAT = 1`` saturate to ``[-2**(ACC_W-1), 2**(ACC_W-1) - 1]`` or
   ``SAT = 0`` wrap modulo ``2**ACC_W``. Products are exact.
4. **Reduction**: the lane accumulators are added in lane order, ``((a0 + a1) + a2) ...``,
   into one ``ACC_W``-bit result with the same overflow rule after every add.

``matvec`` returns ``out`` (the result), ``selected`` (when ``K`` selects), ``acc_hwm``
(per vector, the largest ``|value|`` any add produced before the overflow rule: the
accumulator width the data needs is ``bits_signed(acc_hwm)``) and ``saturated`` (adds that
over- or underflowed). The order of adds matters only once an add overflows; below that
every order gives the exact dot product.

``matvec_torch`` is the fast path: the same results, on torch tensors. A vector whose
outputs all have ``sum_i |x_i w_i|`` inside the accumulator's range cannot overflow
anywhere, so its outputs are one exact int8 matmul. For the other vectors each lane's sum and
its bound ``sum_t |x w|`` are int8 matmuls; a lane whose bound is inside the accumulator's
range can never overflow, so its sum is exact, and only the (vector, output, lane)
accumulators that could overflow are replayed product by product in step order, as the
NumPy model does; the reduction over lanes then runs as in ``matvec``. It returns
``acc_bound`` (the largest ``sum_i |x_i w_i|`` per vector, an upper bound on every partial
sum) instead of the exact high-water mark.
"""

from __future__ import annotations

import numpy as np
import torch

from ..intkernels import int8_matmul

TIES = ("low_index",)


def _check(lanes: int, acc_w: int, sat: int, k: int, tie: str) -> None:
    if lanes < 1 or not 2 <= acc_w <= 62 or sat not in (0, 1) or k < 0:
        raise ValueError(f"LANES={lanes} ACC_W={acc_w} SAT={sat} K={k}: out of range")
    if tie not in TIES:
        raise ValueError(f"TIE={tie!r}: implemented tie rules are {TIES}")


def _fix_np(v: np.ndarray, acc_w: int, sat: int) -> np.ndarray:
    lo, hi = -(1 << (acc_w - 1)), (1 << (acc_w - 1)) - 1
    if sat:
        return np.clip(v, lo, hi)
    return ((v - lo) % (1 << acc_w)) + lo


def select_np(x: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the ``k`` largest ``|x|`` per row, lowest index first among ties."""
    n = x.shape[-1]
    if not 0 < k < n:
        return np.ones(x.shape, dtype=bool)
    order = np.argsort(-np.abs(x), axis=-1, kind="stable")[:, :k]
    mask = np.zeros(x.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=-1)
    return mask


def matvec(
    x,
    w,
    LANES: int = 16,
    ACC_W: int = 32,
    SAT: int = 1,
    K: int = 0,  # noqa: N803
    TIE: str = "low_index",
) -> dict[str, np.ndarray]:
    """The unit on int64 arrays ``x`` (rows, n_in) and ``w`` (n_out, n_in)."""
    _check(LANES, ACC_W, SAT, K, TIE)
    x = np.asarray(x, dtype=np.int64)
    w = np.asarray(w, dtype=np.int64)
    rows, n = x.shape
    mask = select_np(x, K)
    xs = np.where(mask, x, 0)
    steps = -(-n // LANES)
    pad = steps * LANES - n
    xs = np.pad(xs, ((0, 0), (0, pad)))
    wp = np.pad(w, ((0, 0), (0, pad)))
    acc = np.zeros((rows, w.shape[0], LANES), dtype=np.int64)
    hwm = np.zeros(rows, dtype=np.int64)
    sat = np.zeros(rows, dtype=np.int64)
    for t in range(steps):
        s = slice(t * LANES, (t + 1) * LANES)
        v = acc + xs[:, None, s] * wp[None, :, s]
        hwm = np.maximum(hwm, np.abs(v).max(axis=(1, 2)))
        acc = _fix_np(v, ACC_W, SAT)
        sat += (acc != v).sum(axis=(1, 2))
    out = acc[:, :, 0]
    for lane in range(1, LANES):
        v = out + acc[:, :, lane]
        hwm = np.maximum(hwm, np.abs(v).max(axis=1))
        out = _fix_np(v, ACC_W, SAT)
        sat += (out != v).sum(axis=1)
    res = {"out": out, "acc_hwm": hwm, "saturated": sat}
    if 0 < K < n:
        res["selected"] = mask
    return res


def _fix_t(v: torch.Tensor, acc_w: int, sat: int) -> torch.Tensor:
    lo, hi = -(1 << (acc_w - 1)), (1 << (acc_w - 1)) - 1
    if sat:
        return v.clamp(lo, hi)
    return torch.remainder(v - lo, 1 << acc_w) + lo


def select_torch(x: torch.Tensor, k: int) -> torch.Tensor:
    n = x.shape[-1]
    if not 0 < k < n:
        return torch.ones_like(x, dtype=torch.bool)
    order = torch.sort(x.abs(), dim=-1, descending=True, stable=True).indices[:, :k]
    return torch.zeros_like(x, dtype=torch.bool).scatter_(-1, order, True)


def _lanes_torch(
    xs: torch.Tensor, w: torch.Tensor, lanes: int, acc_w: int, sat: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(out, saturated, bound)`` for the rows of ``xs`` (selection already applied)."""
    rows, n = xs.shape
    n_out = w.shape[0]
    hi = (1 << (acc_w - 1)) - 1
    steps = -(-n // lanes)
    pad = steps * lanes - n
    xl = torch.nn.functional.pad(xs, (0, pad)).view(rows, steps, lanes)
    wl = torch.nn.functional.pad(w, (0, pad)).view(n_out, steps, lanes)
    lane_sum = torch.empty(lanes, rows, n_out, dtype=torch.long, device=xs.device)
    lane_bound = torch.empty_like(lane_sum)
    for lane in range(lanes):  # exact lane sums and their bounds sum_t |x w|
        xa, wa = xl[:, :, lane].contiguous(), wl[:, :, lane].contiguous()
        lane_sum[lane] = int8_matmul(xa, wa)
        lane_bound[lane] = int8_matmul(xa.abs(), wa.abs())
    nsat = torch.zeros(rows, dtype=torch.long, device=xs.device)
    # A lane whose bound is inside the range never overflows: its sum is exact. The others
    # are replayed product by product, in step order, as the NumPy model does.
    lane_idx, r_idx, o_idx = torch.nonzero(lane_bound > hi, as_tuple=True)
    if lane_idx.numel():
        a = xl[r_idx, :, lane_idx]  # (n, steps)
        b = wl[o_idx, :, lane_idx]
        acc = torch.zeros(lane_idx.numel(), dtype=torch.long, device=xs.device)
        events = torch.zeros_like(acc)
        for t in range(steps):
            v = acc + a[:, t] * b[:, t]
            acc = _fix_t(v, acc_w, sat)
            events += acc != v
        lane_sum[lane_idx, r_idx, o_idx] = acc
        nsat.index_add_(0, r_idx, events)
    out = lane_sum[0]
    for lane in range(1, lanes):  # reduction in lane order
        v = out + lane_sum[lane]
        out = _fix_t(v, acc_w, sat)
        nsat += (out != v).sum(dim=1)
    return out, nsat, lane_bound.sum(dim=0).max(dim=1).values


def matvec_torch(
    x: torch.Tensor,
    w: torch.Tensor,
    LANES: int = 16,  # noqa: N803
    ACC_W: int = 32,  # noqa: N803
    SAT: int = 1,  # noqa: N803
    K: int = 0,  # noqa: N803
    TIE: str = "low_index",  # noqa: N803
    block: int = 256,
) -> dict[str, torch.Tensor]:
    """``matvec`` on torch int64 tensors (any device), ``block`` rows at a time."""
    _check(LANES, ACC_W, SAT, K, TIE)
    n = x.shape[1]
    if x.abs().max() > 127 or w.abs().max() > 127:
        raise ValueError("matvec_torch's fast path takes operands of at most 8 bits")
    mask = select_torch(x, K)
    xs = torch.where(mask, x, torch.zeros_like(x))
    bound = int8_matmul(xs.abs(), w.abs())  # >= |every partial sum| of an output
    out = int8_matmul(xs, w)  # exact: right wherever no add can overflow
    sat = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    rows = torch.nonzero((bound > (1 << (ACC_W - 1)) - 1).any(dim=1)).flatten()
    for lo in range(0, rows.numel(), block):  # vectors where some add could overflow
        r = rows[lo : lo + block]
        out[r], sat[r], _ = _lanes_torch(xs[r], w, LANES, ACC_W, SAT)
    res = {"out": out, "saturated": sat, "acc_bound": bound.max(dim=1).values}
    if 0 < K < n:
        res["selected"] = mask
    return res


__all__ = ["matvec", "matvec_torch", "select_np", "select_torch"]
