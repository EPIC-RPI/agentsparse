"""Captured tensors into the hardware flow (contract ``docs/contracts/bridge.md``).

A capture (``<name>.npz`` + ``<name>.capture.json``, written by ``tmi capture``) holds the
real inputs, weights and outputs of one model module. This package loads and validates
it, quantizes it exactly as the shared specification says, replays it through golden-model
tests and cocotb testbenches (``asp regress --replay``), checks that the golden model and
the policy agree on it, and turns the injector's evaluation documents into records::

    from agentsparse import bridge
    cap = bridge.load("captures/model.layers.10.mlp.down_proj")
    spec = bridge.spec(".")                  # the study's spec.json
    ints = bridge.quantize(cap.arrays, spec)  # input_int, input_scale, weight_int, ...
    bridge.check(cap, spec)                  # bit-equal to the capture's own integers

NumPy is the only third-party dependency; nothing here imports torch.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# ``spec`` has no NumPy and is imported eagerly: the submodule and the function share a
# name, and the function must win. Its ``Spec`` class is the injector's parser's
# (``bridge.injector``), loaded on first use.
from .errors import BridgeError
from .spec import check_spec, load_spec, spec

# Lazy: ``asp`` builds its parser by importing ``agentsparse.bridge.cli``, which imports this
# package; NumPy (capture, quant) loads only when one of these names is first used.
_LAZY = {
    "Capture": "capture", "find": "capture", "load": "capture", "slice_capture": "capture",
    "QuantMismatch": "quant", "check": "quant", "quantize": "quant",
    "Spec": "spec",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BridgeError",
    "Capture",
    "QuantMismatch",
    "Spec",
    "check",
    "check_spec",
    "find",
    "load",
    "load_spec",
    "quantize",
    "slice_capture",
    "spec",
]
