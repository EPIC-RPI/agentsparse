"""Dynamic per-token top-k activation sparsity on a Linear's input.

The reference example of a *dynamic* policy: nothing is decided at injection
time — on every forward call, only the ``k`` input features with the largest
magnitude (per input vector) reach the wrapped module; the rest are zeroed.

Hardware vocabulary: a matrix-vector unit fed this way reads only the ``k``
weight *columns* that meet a kept activation. ``stats()`` reports, per target,
the columns read per input vector and the weight bytes that implies at
``weight_bits`` per element (one matvec per input vector, no reuse of columns
across vectors), next to the dense figure. ``achieved_activation_density``
counts non-zeros however they arose (mask, ReLU-like zeros, or quantization).

Ties: ``tie="any"`` (default) keeps whatever ``torch.topk`` keeps among equal
magnitudes; ``tie="low_index"`` keeps the lowest feature indices among them,
deterministically — the rule a hardware selector can state. Ties are rare in
float but common on the fixed-point path: on int8 inputs of TinyLlama's
``down_proj`` at k=704 about 139 inputs share the boundary magnitude for about
70 remaining slots, so the tie rule decides a tenth of the selected set.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..metrics import RunningMean
from ..policy import Policy


class TopKActivation(Policy):
    """Keep the k largest-|x| input features per input vector (``k`` integer, or ``keep``
    as a fraction of the input width; default keep=0.5; ``tie`` any or low_index); reports
    columns and weight bytes read at ``weight_bits``."""

    name = "topk_activation"
    summable_stats = ("vectors", "weight_bytes_read", "weight_bytes_dense")
    headline_stats = ("achieved_activation_density", "columns_read", "weight_bytes_read")

    def __init__(
        self,
        keep: float | None = None,
        k: int | None = None,
        weight_bits: int = 8,
        tie: str = "any",
    ) -> None:
        if keep is not None and k is not None:
            raise ValueError("give k (columns) or keep (fraction), not both")
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
            raise ValueError(f"k must be a positive integer, got {k!r}")
        if keep is not None and not 0.0 < keep <= 1.0:
            raise ValueError(f"keep must be in (0, 1], got {keep}")
        if not isinstance(weight_bits, int) or weight_bits < 1:
            raise ValueError(f"weight_bits must be a positive integer, got {weight_bits!r}")
        if tie not in ("any", "low_index"):
            raise ValueError(f"tie must be 'any' or 'low_index', got {tie!r}")
        config: dict[str, Any] = {}
        if keep is None and k is None:
            keep = 0.5  # the historical default, recorded so old documents read the same
        if keep is not None:
            config["keep"] = keep
        if k is not None:
            config["k"] = k
        if weight_bits != 8:
            config["weight_bits"] = weight_bits
        if tie != "any":
            config["tie"] = tie
        super().__init__(**config)
        self.tie = tie
        self.keep = keep
        self.k = k
        self.weight_bits = weight_bits
        self._density = RunningMean()
        self._vectors = 0
        self._in = 0
        self._out = 0

    def prepare(self, module: nn.Module) -> None:
        self._in = int(getattr(module, "in_features", 0) or 0)
        self._out = int(getattr(module, "out_features", 0) or 0)

    def columns(self, features: int) -> int:
        """Columns kept for an input of width ``features``."""
        if self.k is not None:
            return min(self.k, features)
        return max(1, int(round(self.keep * features)))

    def _kept(self, x: torch.Tensor, k: int) -> torch.Tensor:
        if self.tie == "low_index":  # stable sort: equal magnitudes keep index order
            return torch.sort(x.abs(), dim=-1, descending=True, stable=True).indices[..., :k]
        return x.abs().topk(k, dim=-1).indices

    def select(self, x: torch.Tensor) -> torch.Tensor:
        """Indices of the kept features per vector, ``(..., k)``, ascending."""
        return self._kept(x, self.columns(x.shape[-1])).sort(dim=-1).values

    def forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        features = x.shape[-1]
        k = self.columns(features)
        if k < features:
            kept = self._kept(x, k)
            mask = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, kept, True)
            x = x * mask
        self._in = self._in or features
        self._vectors += x.numel() // features
        self._density.update((x != 0).float().mean().item(), weight=x.numel())
        return module(x)

    def extras(self, module: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"selected": self.select(x)}

    def stats(self) -> dict[str, Any]:
        cols = self.columns(self._in) if self._in else None
        elem = self.weight_bits / 8
        per_vec = cols * self._out * elem if cols is not None else None
        dense_vec = self._in * self._out * elem if self._in else None
        out: dict[str, Any] = {
            "keep": self.keep,
            "k": self.k,
            "weight_bits": self.weight_bits,
            "tie": self.tie,
            "achieved_activation_density": self._density.mean,
            "calls": self._density.count,
            "in_features": self._in or None,
            "out_features": self._out or None,
            "columns_read": cols,
            "column_density": cols / self._in if cols is not None else None,
            "vectors": self._vectors,
            "weight_bytes_read_per_vector": per_vec,
            "weight_bytes_read": per_vec * self._vectors if per_vec is not None else None,
            "weight_bytes_dense": dense_vec * self._vectors if dense_vec is not None else None,
        }
        return out
