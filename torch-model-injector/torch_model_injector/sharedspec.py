"""The shared specification (``spec.json``, the hardware framework's contract ``bridge.md``)
and its quantization arithmetic, without torch: the one parser the injector and the
hardware framework (``agentsparse.bridge.spec``, ``agentsparse.bridge.quant``) both use.

NumPy is the only dependency, and only for the arithmetic; importing this module never
imports torch (``torch_model_injector``'s package ``__init__`` is lazy), so the hardware
environment, which has no torch, imports it as it is::

    from torch_model_injector.sharedspec import load_shared_spec, quantize_array
    spec = load_shared_spec("spec.json")
    q, s = quantize_array(x, spec.input)

The format (version 1)::

    {"format": 1,
     "params": {"K": 704, "N_IN": 5632},
     "quant": {"input":  {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
               "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
               "law": "vllm"},
     "arithmetic": {"cell": "module:function", "params": {"K": 4}}}

Rules (one set for both tools; until 2026-11-23 the two readers differed, the injector
warning where the hardware side refused):

- ``format`` 1, and only the keys ``format``, ``params``, ``quant``, ``arithmetic``: an
  unknown key is an error, because an ignored quantization field would change the numbers
  silently.
- ``quant`` has exactly ``input`` and ``weight``, and optionally ``law``; each operand takes
  ``dtype`` (``int2`` .. ``int16``, default ``int8``), ``scheme`` (``symmetric``) and
  ``scale`` (``per_row_absmax`` or ``per_tensor_absmax``, default ``per_tensor_absmax``);
  ``law`` is ``vllm`` (the default since 2026-11-24) or ``div`` (the law before). A spec
  *file* with ``quant`` and no ``law`` is read under the default with a ``LawNotStated``
  warning: a file written before 2026-11-24 meant ``div``.
- ``arithmetic.cell`` is ``exact`` or ``module:function`` (a cell needs ``quant``);
  ``arithmetic.params`` are the cell's keyword arguments, JSON scalars keyed by
  identifiers other than ``a`` and ``b``, and need a non-exact cell.

Quantization (``symmetric``), in float32: ``qmax = 2**(bits-1) - 1``, ``s = absmax / qmax``
(1 where ``absmax`` is 0) and the codes under the spec's linear ``law`` (``LAWS``):

- ``vllm`` (the default; the law of the published W8A8 checkpoint's reference runtime,
  vLLM 0.8.4's ``scaled_int8_quant`` + ``cutlass_scaled_mm``, adopted 2026-11-24,
  ``docs/W8A8_CHECKPOINT.md``): **input** codes ``clamp(round_half_even(x * r), -qmax,
  qmax)`` with one reciprocal per scale group ``r = fl32(qmax / absmax)`` (0 where
  ``absmax`` is 0); the linear's epilogue is ``s_x * fl32(s_w * fl32(acc))``, rounded once
  to the model dtype. Weight codes quantized here (not stored ones) are made by division
  as before: the reference runtime has no weight rule (its codes are stored), and the
  weight is quantized once, off line. **Degenerate range** ``0 < absmax < qmax /
  FLT_MAX`` (below ``3.7e-37`` for int8, ``9.6e-35`` for int16; normal float32 and
  bfloat16 values): ``r`` overflows to +inf, as it does in the reference runtime, whose
  ``cvt.rni.sat.s8(x * r)`` saturates +-inf and converts NaN to 0. The rule here is the
  same, written once as :func:`multiply_codes`: a NaN product (``0 * inf``) is code 0,
  +-inf saturates to +-qmax. In that range a nonzero element's code is its sign times
  ``qmax`` and a zero's is 0; the scale stays ``fl32(absmax / qmax)``. The torch path
  (``fixed_point.quantize_parts``) follows this definition; ``tests/test_w8a8_law.py``
  holds the two to it on such rows. Only that ``0 * inf`` (an element ``x == 0``) is
  taken as code 0.
- ``div`` (the law until 2026-11-24, kept so documents and records made with it can be
  reproduced): codes ``clamp(round_half_even(x / s), -qmax, qmax)`` for both operands; the
  epilogue ``fl32(acc) * fl32(s_x * s_w)``.

**Non-finite operands** (a NaN or +-inf in the array, under either law, in NumPy and
torch alike): refused with ``ValueError``; no code is made from them.

The two differ on rounding boundaries only: one code in about 1e-5 (by one), and the
epilogue by one float32 rounding. Each ``QuantSpec`` carries its operand's code rule
(``codes``: ``divide`` or ``multiply``), so :func:`quantize_array` with ``spec.input``
follows the law without being told.
``scale_rounding`` names how ``absmax / qmax`` is rounded: ``"div"`` (the formula; torch on
CPU) or ``"reciprocal"`` (``absmax * fl(1/qmax)``: torch on CUDA divides a tensor by a
scalar so, which moves a few scales by one ulp).
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPEC_FORMAT = 1
SPEC_FILE = "spec.json"
TOP_KEYS = frozenset({"format", "params", "quant", "arithmetic"})
QUANT_KEYS = frozenset({"dtype", "scheme", "scale"})
#: the linear laws (``quant.law``): ``vllm`` (default since 2026-11-24) and ``div`` (before)
LAWS = ("vllm", "div")
DEFAULT_LAW = "vllm"
#: the law every document written before ``quant.law`` existed was computed with
LEGACY_LAW = "div"
#: an operand's code rule: ``x / s`` or ``x * fl32(qmax / absmax)``
CODE_RULES = ("divide", "multiply")
SCALES = ("per_tensor_absmax", "per_row_absmax")
SCHEMES = ("symmetric",)
QUANT_DEFAULTS = {"dtype": "int8", "scheme": "symmetric", "scale": "per_tensor_absmax"}
ROUNDINGS = ("div", "reciprocal")


class SpecError(ValueError):
    """A specification (policy spec or shared specification) that cannot be used."""


class LawNotStated(UserWarning):
    """A shared spec *file* with ``quant`` but no ``quant.law``: it is read under the
    default law (``vllm`` since 2026-11-24), but a file written before that date meant
    ``div``, the law its documents were computed with. Stating the law silences it."""


@dataclass(frozen=True)
class QuantSpec:
    """One operand's quantization: ``intN``, symmetric, absmax scale per tensor or row, and
    how its codes are made (``codes``: ``divide`` = ``x / s``, ``multiply`` = ``x *
    fl32(qmax / absmax)``; set by the spec's ``law`` for the input, ``divide`` for weights).
    ``to_json`` is the operand's block of the file, without ``codes`` (the law says it)."""

    dtype: str
    scheme: str
    scale: str
    codes: str = "divide"

    @property
    def bits(self) -> int:
        return int(self.dtype[3:])

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1

    def to_json(self) -> dict[str, str]:
        return {"dtype": self.dtype, "scheme": self.scheme, "scale": self.scale}

    as_dict = to_json


@dataclass
class SharedSpec:
    """A parsed shared specification."""

    raw: dict[str, Any]
    path: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    input: QuantSpec | None = None
    weight: QuantSpec | None = None
    cell: str = "exact"
    cell_params: dict[str, Any] = field(default_factory=dict)
    sha256: str | None = None
    #: the linear law (``LAWS``); stated in the file (``quant.law``) or the default
    law: str = DEFAULT_LAW

    @property
    def fixed_point(self) -> bool:
        return self.input is not None and self.weight is not None

    @property
    def stem(self) -> str:
        return Path(self.path).stem if self.path else "spec"

    @property
    def cell_label(self) -> str:
        """The cell with its parameters, stable across key order: ``exact``,
        ``module:function`` or ``module:function[CORR=0,K=4]``."""
        return cell_label(self.cell, self.cell_params)

    def quant_json(self) -> dict[str, Any] | None:
        """``{"input": ..., "weight": ...}`` as parsed (defaults filled), or None (float)."""
        if self.input is None or self.weight is None:
            return None
        return {"input": self.input.to_json(), "weight": self.weight.to_json()}

    def describe(self) -> str:
        """One line: ``spec.numerics`` of a capture manifest. The ``div`` law's line is the
        one written before laws existed (old manifests compare equal to it); any other law
        is named at the end."""
        if self.input is None or self.weight is None:
            return f"params only ({', '.join(self.params) or 'none'})"
        line = (f"input {self.input.dtype} {self.input.scale}, weight {self.weight.dtype} "
                f"{self.weight.scale}, cell {self.cell_label}")
        return line if self.law == LEGACY_LAW else f"{line}, law {self.law}"


def _param_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def cell_label(cell: str, params: dict[str, Any] | None = None) -> str:
    """``module:function[CORR=0,K=4]`` (parameters sorted by name), or the bare name."""
    if not params:
        return cell
    return f"{cell}[{','.join(f'{k}={_param_text(params[k])}' for k in sorted(params))}]"


def is_shared_spec(raw: Any) -> bool:
    """A shared specification is an object with ``format`` and none of a policy spec's
    keys (``policy``, ``clauses``); the two document kinds never overlap."""
    return isinstance(raw, dict) and "format" in raw and not ({"policy", "clauses"} & set(raw))


def _quant(raw: Any, where: str, codes: str = "divide") -> QuantSpec:
    if not isinstance(raw, dict):
        raise SpecError(f"{where}: must be an object with {sorted(QUANT_KEYS)}")
    unknown = set(raw) - QUANT_KEYS
    if unknown:
        raise SpecError(
            f"{where}: unsupported keys {sorted(unknown)} (supported: {sorted(QUANT_KEYS)}); "
            "an ignored quantization field would make the evaluation wrong silently")
    q = {**QUANT_DEFAULTS, **raw}
    dtype = q["dtype"]
    if not (isinstance(dtype, str) and dtype.startswith("int") and dtype[3:].isdigit()):
        raise SpecError(f"{where}: dtype {dtype!r} is not intN")
    if not 2 <= int(dtype[3:]) <= 16:
        raise SpecError(f"{where}: dtype {dtype!r}: int2..int16 are supported")
    if q["scheme"] not in SCHEMES:
        raise SpecError(f"{where}: scheme {q['scheme']!r} unsupported; supported: "
                        f"{list(SCHEMES)}")
    if q["scale"] not in SCALES:
        raise SpecError(f"{where}: scale {q['scale']!r} unsupported; supported: "
                        f"{list(SCALES)}")
    return QuantSpec(dtype=dtype, scheme=q["scheme"], scale=q["scale"], codes=codes)


def input_codes(law: str) -> str:
    """The input operand's code rule under ``law`` (weights are always ``divide``)."""
    if law not in LAWS:
        raise SpecError(f"law {law!r}: one of {list(LAWS)}")
    return "multiply" if law == "vllm" else "divide"


def _cell_params(raw: Any, cell: str, where: str) -> dict[str, Any]:
    """``arithmetic.params``: keyword arguments of the cell twin."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SpecError(f"{where}: arithmetic.params must be an object of keyword arguments")
    if raw and cell == "exact":
        raise SpecError(f"{where}: arithmetic.params needs a module:function cell to take them")
    for key, value in raw.items():
        if not (isinstance(key, str) and key.isidentifier()) or key in ("a", "b"):
            raise SpecError(
                f"{where}: arithmetic.params key {key!r} is not a keyword argument name "
                "(a Python identifier other than the operands 'a' and 'b')")
        scalar = isinstance(value, str | bool | int) or (
            isinstance(value, float) and math.isfinite(value))
        if not scalar:
            raise SpecError(
                f"{where}: arithmetic.params.{key} = {value!r}: a cell parameter is a JSON "
                "scalar (string, finite number or boolean)")
    return dict(raw)


def parse_shared_spec(raw: Any, path: str | Path | None = None, text: str | None = None
                      ) -> SharedSpec:
    """A :class:`SharedSpec` from an already-loaded object (``text``: the file's text,
    whose sha256 is the specification's identity; default: the canonical JSON)."""
    spath = None if path is None else str(Path(path).resolve())
    where = f"shared spec {spath or '<inline>'}"
    if not is_shared_spec(raw):
        raise SpecError(f"{where}: not a shared specification (needs 'format', no 'policy')")
    if raw["format"] != SPEC_FORMAT:
        raise SpecError(f"{where}: format {raw['format']!r} unsupported (this reader: "
                        f"{SPEC_FORMAT})")
    extra = set(raw) - TOP_KEYS
    if extra:
        raise SpecError(f"{where}: unknown keys {sorted(extra)} (known: {sorted(TOP_KEYS)}); "
                        "an ignored field would change the numbers silently")
    params = raw.get("params") or {}
    if not isinstance(params, dict):
        raise SpecError(f"{where}: 'params' must be an object")
    spec = SharedSpec(raw=raw, path=spath, params=dict(params))
    spec.sha256 = hashlib.sha256(
        (text if text is not None else json.dumps(raw, sort_keys=True)).encode()).hexdigest()
    quant = raw.get("quant")
    if quant is not None:
        if not isinstance(quant, dict) or set(quant) - {"law"} != {"input", "weight"}:
            raise SpecError(f"{where}: 'quant' needs both 'input' and 'weight', exactly "
                            "(and optionally 'law')")
        law = quant.get("law", DEFAULT_LAW)
        if "law" not in quant and spath is not None:  # a file, which may predate the flip
            warnings.warn(
                f"{where}: no quant.law; read under the default law {DEFAULT_LAW!r}. A spec "
                f"written before 2026-11-24 meant {LEGACY_LAW!r} (its documents' numbers are "
                f"{LEGACY_LAW!r}'s): state \"law\" in the file", LawNotStated, stacklevel=3)
        if law not in LAWS:
            raise SpecError(f"{where}: quant.law {law!r} unsupported; supported: {list(LAWS)} "
                            f"(default {DEFAULT_LAW})")
        spec.law = law
        spec.input = _quant(quant["input"], f"{where}: quant.input", input_codes(law))
        spec.weight = _quant(quant["weight"], f"{where}: quant.weight")
    arith = raw.get("arithmetic") or {}
    if not isinstance(arith, dict) or set(arith) - {"cell", "params"}:
        raise SpecError(f"{where}: 'arithmetic' takes 'cell' and 'params' only")
    cell = arith.get("cell", "exact")
    if not isinstance(cell, str) or (cell != "exact" and ":" not in cell):
        raise SpecError(f"{where}: arithmetic.cell must be 'exact' or 'module:function'")
    if cell != "exact" and not spec.fixed_point:
        raise SpecError(f"{where}: an arithmetic cell needs 'quant' (integer operands)")
    spec.cell = cell
    spec.cell_params = _cell_params(arith.get("params"), cell, where)
    return spec


def load_shared_spec(source: str | Path | dict[str, Any]) -> SharedSpec:
    """Parse a shared specification from a path or an already-loaded object."""
    if isinstance(source, dict):
        return parse_shared_spec(source)
    p = Path(source)
    try:
        text = p.read_text()
    except OSError as e:
        raise SpecError(f"shared spec {p}: {e.strerror}") from None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise SpecError(f"shared spec {p}: not JSON ({e.msg})") from None
    return parse_shared_spec(raw, p, text)


# --------------------------------------------------------------------------- arithmetic
def scale_of(absmax: Any, qmax: int, rounding: str = "div") -> Any:
    """``absmax / qmax`` in float32 under ``rounding``; 1 where absmax is 0 (NumPy)."""
    import numpy as np

    a = np.asarray(absmax, dtype=np.float32)
    if rounding == "div":
        s = a / np.float32(qmax)
    elif rounding == "reciprocal":
        s = a * (np.float32(1) / np.float32(qmax))
    else:
        raise SpecError(f"scale_rounding {rounding!r}: one of {ROUNDINGS}")
    return np.where(a > 0, s, np.float32(1)).astype(np.float32)


def int_dtype(bits: int) -> Any:
    """The smallest NumPy integer type holding ``bits``-bit symmetric codes."""
    import numpy as np

    return np.dtype(np.int8 if bits <= 8 else np.int16)


def inverse_of(absmax: Any, qmax: int) -> Any:
    """``fl32(qmax / absmax)``, the one reciprocal per scale group of the ``vllm`` law; 0
    where absmax is 0 (the codes are 0 there either way); +inf in the degenerate range
    ``0 < absmax < qmax / FLT_MAX`` (the module's notes) (NumPy)."""
    import numpy as np

    a = np.asarray(absmax, dtype=np.float32)
    out = np.zeros_like(a)
    with np.errstate(over="ignore"):  # +inf is the reciprocal there, as in the runtime
        np.divide(np.float32(qmax), a, out=out, where=a > 0)
    return out.astype(np.float32)


def multiply_codes(x: Any, r: Any, qmax: int) -> Any:
    """The ``vllm`` law's codes from float32 ``x`` and its group's reciprocal ``r``:
    ``clamp(round_half_even(fl32(x * r)), -qmax, qmax)`` with a NaN product (``0 * inf``
    in the degenerate range) taken as 0, the reference runtime's ``cvt.rni.sat``. The
    one definition; ``fixed_point.quantize_parts`` is its torch twin (NumPy, float32)."""
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    with np.errstate(invalid="ignore"):  # 0 * inf: NaN, converted to code 0 below
        v = (x * np.asarray(r, dtype=np.float32)).astype(np.float32)
    v = np.where(np.isnan(v) & (x == 0), np.float32(0), v)  # only the 0 * inf case
    return np.clip(np.round(v), -qmax, qmax)


def quantize_array(x: Any, q: QuantSpec, *, scale: Any = None, rounding: str = "div",
                   inverse: Any = None) -> tuple[Any, Any]:
    """``(integers, scale)`` of one operand under ``q`` (NumPy, float32 as the injector
    computes it; the code rule is ``q.codes``). ``scale`` given: used as it is (one per
    row, or one for the array); else per row (``per_row_absmax``) or over the whole array
    (``per_tensor_absmax``).

    ``multiply`` codes need the group's ``absmax`` for their reciprocal. With a given
    ``scale`` it is not known: pass the run's ``inverse`` (``fl32(qmax / absmax)``), else
    it is taken as ``fl32(qmax / fl32(s * qmax))``, which equals the run's for about 99 % of
    int8 scales (``fl32(s * qmax)`` is not always the absmax the scale came from), so a
    code on a rounding boundary can then differ."""
    import numpy as np

    if q.codes not in CODE_RULES:
        raise SpecError(f"code rule {q.codes!r}: one of {list(CODE_RULES)}")
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"an operand is not finite ({int((~np.isfinite(x)).sum())} NaN or "
                         "+-inf elements): no code is made from it (sharedspec)")

    def group(v: Any) -> Any:
        v = np.asarray(v, dtype=np.float32)
        return v.reshape(-1, *([1] * (x.ndim - 1))) if v.size > 1 else v.reshape(())

    r = None
    if scale is not None:
        s = group(scale)
        if q.codes == "multiply":
            r = group(inverse) if inverse is not None else inverse_of(
                (s * np.float32(q.qmax)).astype(np.float32), q.qmax)
    else:
        amax = (np.abs(x).max(axis=-1, keepdims=True) if q.scale == "per_row_absmax"
                else np.abs(x).max())
        s = scale_of(amax, q.qmax, rounding)
        if q.codes == "multiply":
            r = inverse_of(amax, q.qmax)
    ints = np.clip(np.round(x / s), -q.qmax, q.qmax) if r is None else multiply_codes(
        x, r, q.qmax)
    return ints.astype(int_dtype(q.bits)), s


def dequantize_array(acc: Any, s_x: Any, s_w: Any, law: str = DEFAULT_LAW) -> Any:
    """The linear's epilogue in float32 (NumPy): ``acc`` (rows, out) integers, ``s_x`` one
    scale per row (or one), ``s_w`` one per output. ``vllm``: ``s_x * fl32(s_w *
    fl32(acc))``; ``div``: ``fl32(acc) * fl32(s_x * s_w)``. The caller adds any bias and
    rounds once to the model dtype."""
    import numpy as np

    a = np.asarray(acc).astype(np.float32)  # int -> fp32, round to nearest even
    sx = np.asarray(s_x, dtype=np.float32)
    sx = sx.reshape(-1, 1) if sx.size > 1 else sx.reshape(())
    sw = np.asarray(s_w, dtype=np.float32).reshape(1, -1)
    if law == "vllm":
        return (sx * (sw * a).astype(np.float32)).astype(np.float32)
    if law == "div":
        return (a * (sx * sw).astype(np.float32)).astype(np.float32)
    raise SpecError(f"law {law!r}: one of {list(LAWS)}")


__all__ = ["CODE_RULES", "DEFAULT_LAW", "LAWS", "LEGACY_LAW", "QUANT_DEFAULTS", "ROUNDINGS",
           "LawNotStated",
           "SCALES", "SCHEMES", "SPEC_FILE", "SPEC_FORMAT", "QuantSpec", "SharedSpec",
           "SpecError", "cell_label", "dequantize_array", "input_codes", "int_dtype",
           "inverse_of", "is_shared_spec", "load_shared_spec", "multiply_codes",
           "parse_shared_spec",
           "quantize_array", "scale_of"]
