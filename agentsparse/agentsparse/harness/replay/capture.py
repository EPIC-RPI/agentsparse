"""Captured tensors in the bridge format (docs/contracts/bridge.md), as the replay core needs
them: load and quantize through :mod:`agentsparse.bridge` (one implementation: the
bridge's reader and its float32 quantization, the injector's arithmetic), cut to the core's
RAM sizes; and a small synthetic capture generator for tests.

A capture is ``<name>.npz`` (arrays by role: ``input``, ``weight``, optional ``bias``,
``output``) plus ``<name>.capture.json`` (the manifest).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.bridge import capture as bridge_capture
from agentsparse.bridge import quant as bridge_quant
from agentsparse.bridge.errors import BridgeError
from agentsparse.bridge.spec import Spec
from agentsparse.bridge.spec import parse as parse_spec

FORMAT = bridge_capture.FORMAT
DEFAULT_QUANT = {
    # Per row (per token) for inputs, as bridge.md recommends: per-tensor input scales
    # cost heavily in accuracy and are rarely what a unit does.
    "input": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
    "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
}


class CaptureError(ValueError):
    """A capture is missing, malformed or does not fit the replay core."""


def paths(path: str | Path) -> tuple[Path, Path, str]:
    """``(npz, manifest, name)`` for a capture given by either file or the common stem."""
    p = Path(path)
    text = str(p)
    for suffix in (".capture.json", ".npz"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    stem = Path(text)
    return stem.with_name(stem.name + ".npz"), stem.with_name(stem.name + ".capture.json"), \
        stem.name


def load(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Arrays and manifest of a capture, read and validated by the bridge
    (``bridge.capture.load``); the replay core also needs a weight."""
    try:
        cap = bridge_capture.load(path)
    except BridgeError as exc:
        raise CaptureError(str(exc)) from exc
    if "weight" not in cap.arrays and "weight_int" not in cap.arrays:
        raise CaptureError(f"capture {cap.stem}: no 'weight' array")
    return cap.arrays, cap.manifest


def study_spec(spec: dict[str, Any] | None) -> Spec:
    """The bridge :class:`~agentsparse.bridge.spec.Spec` the replay quantizes by: the
    ``quant`` of ``spec`` (a ``spec.json`` object, or a partial ``{"quant": ...}``) over
    :data:`DEFAULT_QUANT`, role by role, and its linear law (``quant.law``; not stated:
    the shared spec's default)."""
    quant = (spec or {}).get("quant") or {}
    merged: dict[str, Any] = {role: {**DEFAULT_QUANT[role], **(quant.get(role) or {})}
                              for role in ("input", "weight")}
    if "law" in quant:
        merged["law"] = quant["law"]
    try:
        return parse_spec({"format": 1, "quant": merged})
    except BridgeError as exc:
        raise CaptureError(str(exc)) from exc


def quantize(arrays: dict[str, np.ndarray], spec: dict[str, Any] | None = None
             ) -> dict[str, np.ndarray]:
    """Symmetric integer quantization of ``input`` (``S x N``) and ``weight`` (``M x N``)
    by the ``quant`` section of a shared specification (default: int8, per-row scales
    for both), computed by ``bridge.quant`` in float32 as the injector does. Returns
    ``x``, ``w`` (int64) and ``x_scale``, ``w_scale``. A ``per_tensor_absmax`` rule uses
    the capture's own scale (``input_scale`` / ``weight_scale``): a capture does not hold
    the array the injector took that scale over.

    With no ``spec`` and a capture that already holds the injector's integers
    (``input_int``, ``weight_int`` and their scales, written under the study's spec), those
    are used as they are: the replay then sees exactly the operands the accuracy run saw."""
    if spec is None and "input_int" in arrays and "weight_int" in arrays:
        return {"x": np.asarray(arrays["input_int"], dtype=np.int64).reshape(
                    -1, arrays["input_int"].shape[-1]),
                "w": np.asarray(arrays["weight_int"], dtype=np.int64),
                "x_scale": np.asarray(arrays.get("input_scale", np.ones(1))),
                "w_scale": np.asarray(arrays.get("weight_scale", np.ones(1)))}
    sp = study_spec(spec)
    x = np.asarray(arrays["input"])
    x = x.reshape(-1, x.shape[-1])
    w = np.asarray(arrays["weight"])
    if w.ndim != 2 or w.shape[1] != x.shape[1]:
        raise CaptureError(f"weight {w.shape} does not match input rows of {x.shape[1]}")
    scales = {role: arrays[f"{role}_scale"] for role in ("input", "weight")
              if getattr(sp, role).scale == "per_tensor_absmax" and f"{role}_scale" in arrays}
    inverses = ({"input": arrays["input_inverse"]}  # format 2: the run's reciprocal
                if "input" in scales and "input_inverse" in arrays else None)
    try:
        q = bridge_quant.quantize({"input": x, "weight": w}, sp, scales=scales,
                                  inverses=inverses)
    except BridgeError as exc:
        raise CaptureError(str(exc)) from exc
    return {"x": q["input_int"].astype(np.int64), "w": q["weight_int"].astype(np.int64),
            "x_scale": q["input_scale"].reshape(-1, 1), "w_scale": q["weight_scale"].reshape(-1, 1)}


def cut(q: dict[str, np.ndarray], *, samples: int, n: int, m: int, lanes: int,
        limits: dict[str, int]) -> dict[str, np.ndarray]:
    """The first ``samples`` activation rows, ``n`` input features and ``m`` weight rows,
    checked against the core's RAM sizes (``model.replay.limits``)."""
    x, w = q["x"], q["w"]
    samples, n, m = min(samples, x.shape[0]), min(n, x.shape[1]), min(m, w.shape[0])
    n -= n % lanes
    if n == 0:
        raise CaptureError(f"fewer than LANES = {lanes} input features")
    chunks = n // lanes
    if chunks > limits["max_chunks"] or m > limits["max_rows"] or \
            m * chunks > limits["max_weight_words"]:
        raise CaptureError(f"n={n}, m={m} exceed the core's RAMs {limits}")
    return {"xs": x[:samples, :n], "w": w[:m, :n]}


def write_synthetic(
    out_dir: str | Path,
    name: str = "synthetic",
    *,
    samples: int = 8,
    n_in: int = 256,
    n_out: int = 64,
    seed: int = 0,
    heavy_tail: bool = True,
) -> Path:
    """A capture of a random linear layer in the bridge format. With ``heavy_tail`` the
    activations are Student-t distributed (a few large outliers, as in LLM activations), so
    int8 quantization leaves most values small. Returns the manifest path."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = (rng.standard_t(3, (samples, n_in)) if heavy_tail else rng.standard_normal(
        (samples, n_in))).astype(np.float32)
    w = (rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)).astype(np.float32)
    b = np.zeros(n_out, dtype=np.float32)
    y = x @ w.T + b
    np.savez(out / f"{name}.npz", input=x, weight=w, bias=b, output=y)
    manifest = {
        "format": FORMAT,
        "model": "synthetic",
        "revision": None,
        "module": "synthetic.linear",
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                   for k, v in (("input", x), ("weight", w), ("bias", b), ("output", y))},
        "samples": samples,
        "source": {"generator": "agentsparse.harness.replay.capture.write_synthetic",
                   "seed": seed, "heavy_tail": heavy_tail},
        "policy": None,
        "tool": {"name": "agentsparse", "version": _version()},
    }
    path = out / f"{name}.capture.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    return path


def _version() -> str:
    from agentsparse import __version__

    return __version__
