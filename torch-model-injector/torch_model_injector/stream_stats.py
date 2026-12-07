"""Streaming statistics of a fixed-point target: what sizes the hardware.

While the model runs, each target's ``LayerStats`` accumulates, over every input vector
that reaches it (``tmi eval --stream-stats``):

- ``input_int`` / ``weight_int``: the histogram of the quantized operands (one bin per
  integer value), their minimum and maximum;
- ``input_scale``: the range of the per-row (or per-tensor) input scales;
- ``nonzero_inputs_per_row``: how many inputs of each vector are non-zero after the policy
  (the K a selecting unit actually sees; quantization zeros count as zero);
- ``acc``: the range of the integer results, ``abs_max`` and the signed width that holds
  it (``bits``). With exact products, also ``abs_sum_max``, the largest ``sum_i |x_i w_i|``
  of any output: an upper bound on every partial sum in **any** accumulation order, so a
  ``abs_sum_bits`` accumulator can never overflow (``bits`` is only a lower bound for the
  partial sums, which depend on the order);
- with a unit in the loop (``unit_model``), what its golden model reports: ``selected``
  (per-row counts and per-input selection frequency), ``acc_hwm`` (largest partial
  accumulator, exact), ``acc_bound`` (an upper bound on it) and ``saturated`` events.

``write(path, stats, meta)`` stores them as one small JSON document beside the result
(``<label>.stream.json``, format 1, ``kind: "stream-stats"``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .intkernels import int8_matmul

FORMAT = 1
EXACT_HIST_VALUES = 128  # a count histogram with more distinct values is binned
HIST_BINS = 64


def bits_signed(v: int) -> int:
    """Two's complement width that holds ``-v .. v``."""
    return int(v).bit_length() + 1


def _count_hist(counts: torch.Tensor) -> dict[str, Any]:
    """Compress a histogram over 0..n (``counts[k]`` = rows with value k)."""
    c = counts.cpu().long()
    nz = torch.nonzero(c).flatten()
    total = int(c.sum())
    if total == 0:
        return {"rows": 0}
    values = torch.arange(c.numel())
    mean = float((values * c).sum()) / total
    out: dict[str, Any] = {
        "rows": total,
        "min": int(nz[0]),
        "max": int(nz[-1]),
        "mean": round(mean, 3),
    }
    if nz.numel() <= EXACT_HIST_VALUES:
        out["values"] = {str(int(k)): int(c[k]) for k in nz}
    else:
        width = -(-c.numel() // HIST_BINS)
        binned = torch.zeros(HIST_BINS, dtype=torch.long).index_add_(0, values // width, c)
        out["bin_width"] = int(width)
        out["bins"] = binned.tolist()
    return out


def _quantiles(v: torch.Tensor) -> dict[str, float]:
    v = v.double().cpu()
    q = torch.quantile(v, torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], dtype=torch.float64))
    names = ("min", "p50", "p90", "p99", "max")
    return dict(zip(names, (round(float(x), 6) for x in q), strict=True))


class LayerStats:
    """Accumulates the statistics of one ``FixedPointLinear`` (updated after each call)."""

    def __init__(self, fx: Any) -> None:
        self.qin, self.qw = fx.qin, fx.qw
        self.n_in, self.n_out = fx.in_features, fx.out_features
        self.rows = 0
        self.calls = 0
        dev = fx.w_int.device
        self.weight_hist = torch.bincount(
            (fx.w_int.long() + self.qw.qmax).flatten(), minlength=2 * self.qw.qmax + 1
        ).cpu()
        self.input_hist = torch.zeros(2 * self.qin.qmax + 1, dtype=torch.long, device=dev)
        self.nnz_hist = torch.zeros(self.n_in + 1, dtype=torch.long, device=dev)
        self.scale_min = float("inf")
        self.scale_max = 0.0
        self.acc_min = 0
        self.acc_max = 0
        self.abs_sum_max: int | None = None
        self.exact_products = fx.cell is None and fx.unit is None and fx.small
        self.sel_rows = torch.zeros(self.n_in + 1, dtype=torch.long, device=dev)
        self.sel_cols = torch.zeros(self.n_in, dtype=torch.long, device=dev)
        self.has_selection = False
        self.unit_max: dict[str, int] = {}
        self.saturated = 0

    def update(self, fx: Any, q: torch.Tensor, s: torch.Tensor, acc: torch.Tensor) -> None:
        dev = self.input_hist.device
        qi = q.long()
        self.calls += 1
        self.rows += q.shape[0]
        self.input_hist += torch.bincount(
            (qi + self.qin.qmax).flatten(), minlength=self.input_hist.numel()
        ).to(dev)
        self.nnz_hist += torch.bincount((qi != 0).sum(-1), minlength=self.nnz_hist.numel()).to(dev)
        self.scale_min = min(self.scale_min, float(s.min()))
        self.scale_max = max(self.scale_max, float(s.max()))
        if acc.numel():
            self.acc_min = min(self.acc_min, int(acc.min()))
            self.acc_max = max(self.acc_max, int(acc.max()))
        if self.exact_products and q.numel():
            w8 = fx.on_device("w8", q.device)
            bound = int(int8_matmul(qi.abs(), w8.abs()).max())
            self.abs_sum_max = max(self.abs_sum_max or 0, bound)
        extras = getattr(fx.unit, "last_extras", None) if fx.unit is not None else None
        if extras:
            sel = extras.get("selected")
            if sel is not None:
                sel = sel.to(dev).bool()
                self.has_selection = True
                self.sel_rows += torch.bincount(sel.sum(-1), minlength=self.sel_rows.numel())
                self.sel_cols += sel.long().sum(0)
            for key in ("acc_hwm", "acc_bound"):
                if extras.get(key) is not None and extras[key].numel():
                    v = int(extras[key].abs().max())
                    self.unit_max[key] = max(self.unit_max.get(key, 0), v)
            if extras.get("saturated") is not None:
                self.saturated += int(extras["saturated"].sum())

    def to_json(self) -> dict[str, Any]:
        def hist(h: torch.Tensor, qmax: int) -> dict[str, Any]:
            h = h.cpu()
            nz = torch.nonzero(h).flatten()
            return {
                "lo": -qmax,
                "counts": h.tolist(),
                "min": int(nz[0]) - qmax if nz.numel() else None,
                "max": int(nz[-1]) - qmax if nz.numel() else None,
            }

        abs_max = max(abs(self.acc_min), abs(self.acc_max))
        out: dict[str, Any] = {
            "calls": self.calls,
            "rows": self.rows,
            "in_features": self.n_in,
            "out_features": self.n_out,
            "input_int": hist(self.input_hist, self.qin.qmax),
            "weight_int": hist(self.weight_hist, self.qw.qmax),
            "input_scale": {
                "min": self.scale_min if self.rows else None,
                "max": self.scale_max if self.rows else None,
            },
            "nonzero_inputs_per_row": _count_hist(self.nnz_hist),
            "acc": {
                "min": self.acc_min,
                "max": self.acc_max,
                "abs_max": abs_max,
                "bits": bits_signed(abs_max),
            },
        }
        if self.abs_sum_max is not None:
            out["acc"]["abs_sum_max"] = self.abs_sum_max
            out["acc"]["abs_sum_bits"] = bits_signed(self.abs_sum_max)
        if self.has_selection:
            out["selected"] = {
                "per_row": _count_hist(self.sel_rows),
                "per_input_frequency": _quantiles(self.sel_cols.double() / max(1, self.rows)),
                "inputs_never_selected": int((self.sel_cols == 0).sum()),
            }
        if self.unit_max or self.saturated:
            out["unit"] = {
                **{f"{k}_max": v for k, v in self.unit_max.items()},
                **{f"{k}_bits": bits_signed(v) for k, v in self.unit_max.items()},
                "saturated": self.saturated,
            }
        return out


def write(path: str | Path, stats: dict[str, Any], meta: dict[str, Any]) -> Path:
    """Write the streaming statistics document; returns its path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"format": FORMAT, "kind": "stream-stats", **meta, "targets": stats}
    p.write_text(json.dumps(doc, separators=(",", ":")) + "\n")  # compact (78 KB for 22 targets)
    return p


def stats_path(output_path: str | Path) -> Path:
    """``out/<label>.json`` -> ``out/<label>.stream.json``."""
    p = Path(output_path)
    return p.with_name(p.stem + ".stream.json")


__all__ = ["FORMAT", "LayerStats", "bits_signed", "stats_path", "write"]
