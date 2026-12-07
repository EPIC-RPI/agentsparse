"""Quantization exactly as the shared specification defines it (contract ``bridge.md``).

Symmetric, in float32 as the injector computes it: ``qmax = 2**(bits-1) - 1``, ``s = absmax /
qmax`` (``s = 1`` where ``absmax`` is 0) and the codes by the spec's linear law
(``spec.law``, ``torch_model_injector.sharedspec.LAWS``): ``vllm`` (the default since
2026-11-24) makes input codes ``clamp(round_half_even(x * fl32(qmax / absmax)), -qmax,
qmax)``, one reciprocal per vector and a multiply per element; ``div`` (the law before)
``clamp(round_half_even(x / s), -qmax, qmax)``. Weight codes are divided under both. The
parsed operand carries its rule (``Quant.codes``), so nothing here chooses it.
``per_row_absmax``: one scale per last-dimension vector, i.e. per input vector
(token) for ``input`` and per output row for ``weight``. ``per_tensor_absmax``: one scale
for the whole array of one forward call.

**Scale rounding.** ``absmax / qmax`` in float32 is not one number on every device: torch
on CUDA divides a tensor by a Python scalar as a multiplication by the float32 reciprocal
(``absmax * fl(1/qmax)``), torch on CPU divides. The two differ by one ulp on a few rows
(4 of 50 input rows and 1 of 64 weight rows in the TinyLlama layer-10 capture), which
moves an integer now and then (1 of 281,600 inputs there). ``scale_rounding`` names the
rule: ``"div"`` (the formula as written; torch on CPU) or ``"reciprocal"`` (torch on CUDA).
:func:`check` tries both when not told and reports which one reproduces the capture.

A ``per_tensor_absmax`` scale cannot be recomputed from a capture: the capture holds
sampled rows of many forward calls (and only the first weight rows), not the whole array
the scale was taken over. Pass the capture's own scales (``scales=``) instead. Under
``vllm`` the codes then need the run's reciprocal, which the scale gives back exactly for
about 99.2 % of int8 scales only: a format-2 capture stores it (``input_inverse``), and
:func:`check` uses it (``inverses=``); for a per-row input it is recomputed and compared.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import injector
from .errors import BridgeError
from .spec import ROLES

if TYPE_CHECKING:
    from .spec import Quant, Spec

ROUNDINGS = ("div", "reciprocal")


class QuantMismatch(BridgeError):
    """The recomputed integers differ from the capture's own."""

    def __init__(self, message: str, details: dict[str, Any]) -> None:
        super().__init__(message)
        self.details = details


def _arith() -> Any:
    return injector.module("torch_model_injector.sharedspec")


def int_dtype(bits: int) -> np.dtype:
    return _arith().int_dtype(bits)


def scale_of(absmax: np.ndarray, qmax: int, rounding: str = "div") -> np.ndarray:
    """``absmax / qmax`` in float32 under ``rounding``; 1 where absmax is 0 (the shared
    arithmetic, ``torch_model_injector.sharedspec.scale_of``)."""
    sp = _arith()
    try:
        return sp.scale_of(absmax, qmax, rounding)
    except sp.SpecError as exc:
        raise BridgeError(str(exc)) from None


def quantize_one(x: np.ndarray, q: Quant, *, scale: np.ndarray | None = None,
                 rounding: str = "div", role: str = "input",
                 inverse: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(integers, scale)`` for one operand. ``scale`` given: use it (shape broadcastable
    as the capture stores it: one per row, or one for the whole array); ``inverse``: the
    run's reciprocal for ``multiply`` codes with a given scale (a capture's
    ``input_inverse``), else it is rebuilt from the scale."""
    x = np.asarray(x, dtype=np.float32)
    if scale is not None:
        flat = np.asarray(scale, dtype=np.float32).reshape(-1)
        if flat.size not in (1, x.shape[0]):
            raise BridgeError(f"{role}: {flat.size} scales for {x.shape[0]} rows")
        if inverse is not None:
            inverse = np.asarray(inverse, dtype=np.float32).reshape(-1)
            if inverse.size != flat.size:
                # a capture stores one per sample; a per-tensor scale group has one
                if flat.size == 1 and np.all(inverse == inverse[0]):
                    inverse = inverse[:1]
                else:
                    raise BridgeError(f"{role}: {inverse.size} reciprocals for {flat.size} "
                                      "scales")
    elif q.scale != "per_row_absmax":
        raise BridgeError(
            f"{role}: per_tensor_absmax spans the whole array of one forward call, which a "
            "capture does not hold; pass the capture's own scale (take the capture with "
            "--spec so it stores input_scale / weight_scale)"
        )
    kw = {"inverse": inverse} if scale is not None and inverse is not None else {}
    try:
        ints, s = _arith().quantize_array(x, q, scale=flat if scale is not None else None,
                                          rounding=rounding, **kw)
    except ValueError as exc:  # a NaN or +-inf in the capture: no code is made from it
        raise BridgeError(f"{role}: {exc}") from None
    return ints, np.asarray(s, dtype=np.float32).reshape(-1)


def quantize(arrays: dict[str, np.ndarray], spec: Spec, *, scale_rounding: str = "div",
             scales: dict[str, np.ndarray] | None = None,
             inverses: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """``input_int``, ``input_scale``, ``weight_int``, ``weight_scale`` (for the roles
    present in ``arrays``) under ``spec.quant``. ``scales`` maps ``input``/``weight`` to a
    scale to use instead of recomputing one (required for ``per_tensor_absmax``);
    ``inverses`` maps ``input`` to the run's reciprocal for such a scale under ``vllm``
    (a format-2 capture's ``input_inverse``)."""
    if not spec.fixed_point:
        raise BridgeError("spec has no 'quant': nothing to quantize")
    out: dict[str, np.ndarray] = {}
    for role in ROLES:
        if role not in arrays:
            continue
        q = getattr(spec, role)
        ints, s = quantize_one(arrays[role], q, scale=(scales or {}).get(role),
                               rounding=scale_rounding, role=role,
                               inverse=(inverses or {}).get(role))
        out[f"{role}_int"], out[f"{role}_scale"] = ints, s
    return out


def _first(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return f"shape {list(a.shape)} != capture {list(b.shape)}"
    bad = np.argwhere(a != b)
    i = tuple(int(v) for v in bad[0])
    return (f"{len(bad)} of {a.size} differ; first at {list(i)}: recomputed {a[i].item()!r}, "
            f"capture {b[i].item()!r}")


def compare(ours: dict[str, np.ndarray], arrays: dict[str, np.ndarray]) -> dict[str, str]:
    """Array name -> first-mismatch description, for every array that differs."""
    out = {}
    for name, value in ours.items():
        ref = arrays.get(name)
        if ref is not None and (value.shape != ref.shape or not np.array_equal(value, ref)):
            out[name] = _first(value, ref)
    return out


def check(capture: Any, spec: Spec, *, scale_rounding: str | None = None) -> dict[str, Any]:
    """Recompute the capture's integer arrays from its float arrays and compare bit for
    bit. Returns ``{"checked": [...], "rounding": rule}``; raises :class:`QuantMismatch`
    naming the first mismatch when no rule (or not the given one) reproduces them."""
    arrays = capture.arrays
    present = [n for n in ("input_int", "input_scale", "weight_int", "weight_scale")
               if n in arrays]
    if not present:
        return {"checked": [], "rounding": None}
    given: dict[str, np.ndarray] = {}
    for role in ROLES:
        q = getattr(spec, role) if spec.fixed_point else None
        if q is not None and q.scale == "per_tensor_absmax" and f"{role}_scale" in arrays:
            given[role] = arrays[f"{role}_scale"]
    floats = {r: arrays[r] for r in ROLES if r in arrays and f"{r}_int" in arrays}
    rules = [scale_rounding] if scale_rounding else list(ROUNDINGS)
    tried: dict[str, dict[str, str]] = {}
    law = spec.law if spec.fixed_point else None
    inverses, extra = _inverse(spec, arrays, given)
    if inverses or extra:
        present.append("input_inverse")
    for rule in rules:
        ours = quantize(floats, spec, scale_rounding=rule, scales=given, inverses=inverses)
        ours.update(extra)
        bad = compare(ours, arrays)
        if not bad:
            return {"checked": present, "rounding": rule, "law": law}
        tried[rule] = bad
    lines = [f"scale_rounding={rule}: " + "; ".join(f"{n}: {d}" for n, d in bad.items())
             for rule, bad in tried.items()]
    hint = _other_law(floats, spec, rules, given, arrays)
    raise QuantMismatch(
        f"capture {capture.name}: quantizing its float arrays under the study spec "
        f"({spec.describe()}) does not reproduce its integers: " + " | ".join(lines) + hint,
        tried,
    )


def _inverse(spec: Spec, arrays: dict[str, np.ndarray], given: dict[str, np.ndarray]
             ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """A format-2 capture's ``input_inverse`` (law ``vllm``): for a given (per-tensor)
    input scale, ``({"input": it}, {})`` to make the codes with; for a per-row input,
    ``({}, {"input_inverse": recomputed})`` to compare with it. Empty without one (or
    under a law whose input codes are divided)."""
    inv = arrays.get("input_inverse")
    q = spec.input if spec.fixed_point else None
    if inv is None or q is None or q.codes != "multiply" or "input" not in arrays:
        return {}, {}
    if "input" in given:
        return {"input": inv}, {}
    x = np.asarray(arrays["input"], dtype=np.float32)
    amax = np.abs(x.reshape(x.shape[0], -1)).max(axis=-1)
    return {}, {"input_inverse": np.asarray(_arith().inverse_of(amax, q.qmax), np.float32)}


def _other_law(floats: dict[str, np.ndarray], spec: Spec, rules: list[str],
               given: dict[str, np.ndarray], arrays: dict[str, np.ndarray]) -> str:
    """`` (they follow law X)`` when another linear law reproduces the integers: a capture
    taken under the other law (one written before 2026-11-24 is ``div``)."""
    if not spec.fixed_point or "input_int" not in arrays:
        return ""
    sp = _arith()
    for law in sp.LAWS:
        if law == spec.law:
            continue
        raw = dict(spec.raw)
        raw["quant"] = {**raw["quant"], "law": law}
        other = sp.parse_shared_spec(raw)
        # the run's reciprocal when the capture has one and the other law multiplies
        inverses = ({"input": arrays["input_inverse"]} if "input" in given
                    and "input_inverse" in arrays and other.input.codes == "multiply"
                    else None)
        for rule in rules:
            if not compare(quantize(floats, other, scale_rounding=rule, scales=given,
                                    inverses=inverses), arrays):
                return (f" (they follow law {law!r}, scale_rounding={rule}: the capture was "
                        f"taken under another linear law; re-capture it or set quant.law)")
    return ""
