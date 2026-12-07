"""Policy base class: the structured object an algorithm proposal takes.

A policy is constructed from a JSON-serializable config and attached to exactly
one target module by ``inject()``. Static transforms (e.g. weight pruning) live
in ``prepare()``; dynamic behavior (e.g. activation sparsity) lives in
``forward()``. Every policy reports its achieved efficiency through ``stats()``
so accuracy results always carry their efficiency context.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import nn


class Policy:
    """One policy instance per injected module.

    Subclasses must set ``name`` (the registry key) and may override any of
    ``prepare``, ``forward``, ``restore``, and ``stats``. All constructor
    arguments must be JSON-serializable; they are recorded verbatim in
    ``self.config`` for provenance.
    """

    name: ClassVar[str] = "identity"
    #: "module" policies wrap a submodule's forward; "attention" policies (see
    #: ``attention.py``) replace the attention math a transformers model dispatches to.
    kind: ClassVar[str] = "module"
    #: Stats that are additive across targets (counts, bytes): ``summarize`` reports a
    #: ``total_<key>`` sum for these and only these. A byte *rate* (bytes per row) is not
    #: summable; bytes moved over the whole run are.
    summable_stats: ClassVar[tuple[str, ...]] = ()
    #: Stats ``tmi compare`` shows by default for this policy (others need ``--columns``).
    headline_stats: ClassVar[tuple[str, ...]] = ()
    #: Stats that go into the result document's evidence record as metrics, with their
    #: unit (``{"bytes_per_token_kv_head": "bytes"}``): the efficiency context an accuracy
    #: record must carry (AGENTS.md item 4). Read from the summary's ``total_<stat>`` for
    #: a summable stat, ``max_<stat>`` for a maximum, else ``mean_<stat>``.
    record_stats: ClassVar[dict[str, str]] = {}
    #: Stats that are worst cases per target (a maximum): ``summarize`` reports a
    #: ``max_<key>`` over targets for these and no mean (a mean of per-layer maxima is not
    #: a maximum). A stat named ``*_max`` or ``*_absmax`` is treated as one even when not
    #: declared; declare it anyway, so a reader of the policy sees it.
    max_stats: ClassVar[tuple[str, ...]] = ()
    #: Stats named ``*_max`` / ``*_absmax`` that are rates, not worst cases (``summarize``
    #: then reports their mean as for any other stat, and a ``max_`` only if also in
    #: ``max_stats``).
    rate_stats: ClassVar[tuple[str, ...]] = ()
    #: The per-target stat that weights this policy's targets in the summary's means
    #: (``None``: the kind's default, ``metrics.WEIGHTING``: wrapped parameters for module
    #: policies, ``kv_bytes_dense`` for attention policies). A policy that renames or drops
    #: its weight stat gets unweighted means, and the summary's ``weighting`` says so.
    weight_stat: ClassVar[str | None] = None

    def __init__(self, **config: Any) -> None:
        self.config: dict[str, Any] = dict(config)
        self.target_name: str | None = None

    def attach(self, target_name: str, module: nn.Module) -> None:
        """Called once by ``inject()``. Records the target and runs ``prepare``."""
        self.target_name = target_name
        self.prepare(module)

    def prepare(self, module: nn.Module) -> None:
        """One-time setup at injection time; static transforms belong here."""

    def forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Per-call compute. Default: run the wrapped module unchanged."""
        return module(x)

    def restore(self, module: nn.Module) -> None:
        """Undo any in-place changes made by ``prepare``; called by ``uninject()``."""

    def stats(self) -> dict[str, Any]:
        """Achieved-efficiency statistics (JSON-serializable)."""
        return {}

    def extras(self, module: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Policy-specific arrays ``tmi capture`` records next to ``input``/``output`` for
        the captured rows ``x`` (for example the selected column indices). Default: none."""
        return {}

    # ------------------------------------------------------------------ traffic self-check
    # A policy that reports traffic states what must hold of its own numbers; the
    # self-check (``selfcheck.check_traffic``, ``tmi validate SPEC --run``) runs it at the
    # policy's configuration and at its dense setting. See docs/POLICY_AUTHORING.md.
    @classmethod
    def dense_config(cls, config: dict[str, Any], tokens: int) -> dict[str, Any] | None:
        """``config`` changed so the policy reads everything a dense design reads on a cache
        of at most ``tokens`` positions (its traffic ratio must then be exactly that of the
        dense reference), or None when the policy has no dense setting or reports no
        traffic."""
        return None

    def traffic_invariants(self, stats: dict[str, Any], dense: bool) -> list[str]:
        """Problems with ``stats`` (this policy's ``stats()`` after some calls): per-operand
        bytes that do not sum to the total, and, when ``dense``, a ratio against the dense
        reference other than its dense value. Empty: nothing wrong (or nothing reported)."""
        return []

    def to_json(self) -> dict[str, Any]:
        return {"policy": self.name, "kind": self.kind, "config": self.config}

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}({self.config!r})"


class Identity(Policy):
    """No-op policy; useful for wiring tests and overhead baselines."""

    name = "identity"
