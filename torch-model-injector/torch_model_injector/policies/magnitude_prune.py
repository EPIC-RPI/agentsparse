"""Static magnitude-based weight pruning for Linear-like modules.

The textbook baseline for weight sparsity, included as the reference example of
a *static* policy: all work happens in ``prepare``, the forward path is
untouched. Granularities:

- ``"unstructured"``: zero the smallest-|w| weights individually.
- ``"row"``: zero whole output channels (rows of ``weight``) by L2 norm.
- ``"column"``: zero whole input channels (columns) by L2 norm.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..policy import Policy

GRANULARITIES = ("unstructured", "row", "column")


class MagnitudePrune(Policy):
    name = "magnitude_prune"

    def __init__(
        self,
        sparsity: float = 0.5,
        granularity: str = "unstructured",
        keep_original: bool = True,
    ) -> None:
        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
        if granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
        super().__init__(sparsity=sparsity, granularity=granularity, keep_original=keep_original)
        self.sparsity = sparsity
        self.granularity = granularity
        self.keep_original = keep_original
        self._original: torch.Tensor | None = None
        self._achieved: float | None = None

    def prepare(self, module: nn.Module) -> None:
        weight = module.weight.data
        if self.keep_original:
            # Original kept on CPU so restore() is possible without doubling GPU memory.
            self._original = weight.detach().to("cpu", copy=True)

        if self.granularity == "unstructured":
            k = int(round(weight.numel() * self.sparsity))
            if k > 0:
                threshold = weight.abs().flatten().kthvalue(k).values
                weight[weight.abs() <= threshold] = 0.0
        else:
            dim = 1 if self.granularity == "row" else 0  # norm over the other dim
            norms = weight.norm(dim=dim)
            k = int(round(norms.numel() * self.sparsity))
            if k > 0:
                prune_idx = norms.topk(k, largest=False).indices
                if self.granularity == "row":
                    weight[prune_idx, :] = 0.0
                else:
                    weight[:, prune_idx] = 0.0

        self._achieved = (weight == 0).float().mean().item()

    def restore(self, module: nn.Module) -> None:
        if self._original is not None:
            module.weight.data = self._original.to(
                device=module.weight.device, dtype=module.weight.dtype
            )

    def stats(self) -> dict[str, Any]:
        return {
            "target_sparsity": self.sparsity,
            "achieved_weight_sparsity": self._achieved,
        }
