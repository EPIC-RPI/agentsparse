"""Generic target selection: one walker for any PyTorch/HuggingFace model.

Selection composes three filters, all optional beyond the type filter:
module type(s), qualified-name glob patterns (include/exclude), and an
arbitrary predicate. Already-injected wrappers are opaque — the walker never
descends into them, so repeated injection is naturally idempotent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fnmatch import fnmatch

from torch import nn

# Marker attribute set by the InjectedModule wrapper class (avoids a circular import).
INJECTED_MARKER = "_agentsparse_injected"


def select_modules(
    model: nn.Module,
    types: tuple[type[nn.Module], ...] = (nn.Linear,),
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    predicate: Callable[[str, nn.Module], bool] | None = None,
) -> list[tuple[str, nn.Module]]:
    """Return ``(qualified_name, module)`` pairs matching all filters.

    Args:
        model: root module to search (never itself a candidate).
        types: module classes eligible for selection.
        include: glob patterns over qualified names; a candidate must match at
            least one when given (e.g. ``["*mlp*", "*.q_proj"]``).
        exclude: glob patterns removing candidates (applied after include).
        predicate: final arbitrary filter on ``(qualified_name, module)``.
    """
    selected: list[tuple[str, nn.Module]] = []

    def walk(module: nn.Module, prefix: str) -> None:
        for child_name, child in module.named_children():
            qual = f"{prefix}.{child_name}" if prefix else child_name
            if getattr(child, INJECTED_MARKER, False):
                continue  # opaque: never select or descend into injected wrappers
            if (
                isinstance(child, types)
                and (include is None or any(fnmatch(qual, p) for p in include))
                and not (exclude is not None and any(fnmatch(qual, p) for p in exclude))
                and (predicate is None or predicate(qual, child))
            ):
                selected.append((qual, child))
            else:
                walk(child, qual)

    walk(model, "")
    return selected
