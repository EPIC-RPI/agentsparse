"""Operator-frame captures from any policy: the selection of layers, heads and rows, the
grouping into calls and the writing through the hardware framework's reference writer
(``agentsparse.bridge.opframes.write``, format ``operator-frames`` 1.1). Nothing here
knows a policy: a policy hands its frames to an :class:`OperatorCaptureWriter` built with
a :class:`CaptureAdapter`, which turns that policy's frames into the writer's calls and
says which parameters the unit is built for, which describe the frames' data, and which a
call carries (``scaled_page_attention``'s adapter is ``frames.SCALED_PAGE``).

Options (a policy's ``capture={...}``): ``dir`` (required), ``unit`` (a name) or
``operator`` (``"<study dir>::<unit>"``: its signature from the framework's registry),
``layers``, ``kv_heads`` (heads), ``rows`` (spread evenly over a call's rows, the last
always among them), ``model``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CAPTURE_KEYS = ("dir", "unit", "operator", "layers", "kv_heads", "rows", "model")


@dataclass
class CaptureAdapter:
    """What a policy tells the writer about its frames.

    ``calls(items)``: the writer's calls (``stream``, ``resident``, ``expected``,
    ``frames``; ``opframes.write``); ``params(items)``: every parameter of the frames;
    ``build`` / ``frame`` / ``per_call``: which of those names are build parameters (the
    rest that are not ``frame`` or ``per_call``), what the frames' data is, and per-call
    values (put on every call); ``stem(items)``: the capture's file stem; ``signature``:
    the unit's operand signature when the capture names a unit but no study; ``order``:
    a sort key for the items of one flush."""

    calls: Callable[[list[Any]], list[dict[str, Any]]]
    params: Callable[[list[Any]], dict[str, Any]]
    stem: Callable[[list[Any]], str]
    signature: Callable[[], dict[str, Any]]
    frame: tuple[str, ...] = ()
    per_call: tuple[str, ...] = ()
    order: Callable[[Any], Any] | None = None

    def split(self, params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any],
                                                     dict[str, Any]]:
        """``(build, frame, per_call)`` parameters."""
        frame = {k: v for k, v in params.items() if k in self.frame}
        call = {k: v for k, v in params.items() if k in self.per_call}
        build = {k: v for k, v in params.items() if k not in frame and k not in call}
        return build, frame, call


def operator_unit(ref: str) -> tuple[str, dict[str, Any]]:
    """``(unit name, operand signature)`` of a study's operator unit ``"<study dir>::<unit>"``
    through the hardware framework's registry (``agentsparse`` on ``PYTHONPATH``)."""
    try:
        from agentsparse.harness.operator import units
    except ImportError as exc:
        raise ValueError(f"capture operator {ref!r}: needs agentsparse on PYTHONPATH "
                         f"({exc})") from None
    u = units.get(ref)
    return u.name, dict(u.signature)


def commit() -> str | None:
    """This checkout's commit (``-dirty`` with tracked changes under the injector's
    directory), or None (``provenance.checkout_state``: the injector's own repository or
    the single repository holding it)."""
    from .provenance import checkout_state

    head, dirty = checkout_state()
    return f"{head}{'-dirty' if dirty else ''}" if head else None


@dataclass
class OperatorCaptureWriter:
    """Keeps a policy's chosen frames of one call and writes them as one capture
    (:meth:`flush`)."""

    spec: dict[str, Any]
    adapter: CaptureAdapter
    policy: str
    items: list[Any] = field(default_factory=list)
    written: list[Path] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bad = sorted(set(self.spec) - set(CAPTURE_KEYS))
        if bad:
            raise ValueError(f"capture: unknown keys {bad} (known: {list(CAPTURE_KEYS)})")
        if not self.spec.get("dir"):
            raise ValueError("capture: 'dir' (where the captures go) is required")
        if bool(self.spec.get("unit")) == bool(self.spec.get("operator")):
            raise ValueError("capture: one of 'unit' (a name) or 'operator' "
                             "('<study dir>::<unit>')")
        try:
            from agentsparse.bridge import opframes  # noqa: F401
        except ImportError as exc:
            raise ValueError(f"capture: the writer needs agentsparse on PYTHONPATH ({exc})"
                             ) from None
        self.dir = Path(str(self.spec["dir"]))
        if self.spec.get("operator"):
            self.unit, self.signature = self._resolve(str(self.spec["operator"]))
        else:
            self.unit = str(self.spec["unit"])
            self.signature = {**self.adapter.signature(), "unit": self.unit}
        lay, heads = self.spec.get("layers"), self.spec.get("kv_heads")
        self.layers = None if lay is None else {int(v) for v in lay}
        self.kv_heads = None if heads is None else {int(v) for v in heads}
        self.rows = None if self.spec.get("rows") is None else int(self.spec["rows"])

    def _resolve(self, ref: str) -> tuple[str, dict[str, Any]]:
        return operator_unit(ref)

    def wants(self, layer: int, head: int, row: int, n_rows: int) -> bool:
        if self.layers is not None and layer not in self.layers:
            return False
        if self.kv_heads is not None and head not in self.kv_heads:
            return False
        if self.rows is None or self.rows >= n_rows:
            return True
        keep = {int(round(v)) for v in np.linspace(0, n_rows - 1, max(1, self.rows))}
        return row in keep

    def add(self, item: Any) -> None:
        self.items.append(item)

    def flush(self, policy_params: dict[str, Any] | None = None) -> Path | None:
        """Write the kept frames of the call just finished (nothing when none)."""
        if not self.items:
            return None
        from agentsparse.bridge import opframes

        items, self.items = self.items, []
        if self.adapter.order is not None:
            items = sorted(items, key=self.adapter.order)
        build, frame, per_call = self.adapter.split(self.adapter.params(items))
        calls = self.adapter.calls(items)
        if per_call:
            for c in calls:
                c["params"] = {**per_call, **(c.get("params") or {})}
        stem = self.dir / self.adapter.stem(items)
        prov = {"writer": f"{__name__}.OperatorCaptureWriter", "commit": commit(),
                "policy": self.policy, "policy_params": policy_params or {},
                **self.provenance}
        import inspect

        if "frame_params" in inspect.signature(opframes.write).parameters:
            opframes.write(stem, unit=self.unit, signature=self.signature, params=build,
                           frame_params=frame, calls=calls, provenance=prov)
        else:  # a framework before operator-frames 1.1: everything under params
            opframes.write(stem, unit=self.unit, signature=self.signature,
                           params={**build, **frame}, calls=calls, provenance=prov)
        self.written.append(stem)
        return stem


__all__ = ["CAPTURE_KEYS", "CaptureAdapter", "OperatorCaptureWriter", "commit",
           "operator_unit"]
