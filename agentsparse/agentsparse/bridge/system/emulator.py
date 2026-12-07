"""The emulator protocol (``docs/system-check.md``, "The emulator").

An emulator is a NumPy class in the study's ``model/``, a functional reference of the
kernel's arithmetic op by op. Every op is a method declared with :func:`op` (its name,
arithmetic class and dtype); the study writes::

    from agentsparse.bridge.system import Emulator, op

    class MyEmulator(Emulator):
        @op("rmsnorm", cls="fp-library", dtype="float32")
        def rmsnorm(self, x, w): ...
        @op("attn_in_quant", cls="quantiser", quantiser="attn_in_quant")
        def attn_in_quant(self, x):
            ...                                   # v: the value in code units
            return self.codes("attn_in_quant", v), scale
        def layer(self, ly, h_in, history, pos): ...  # -> the next block input
        def head(self, h): ...                       # -> logits
        def embed(self, token): ...                  # optional: block input of layer 0

What the framework provides and requires:

- **Quantisers round through** :meth:`Emulator.codes` with the value in code units. It
  applies the manifest's rule (``half_even`` or ``half_away``, clamped to ``qmax``),
  records a **tap** (the codes and the pre-rounding value, for tie margins), and applies
  **overrides** (codes forced at chosen elements, for tie explanation). A quantiser is
  called at most once per layer call.
- **K/V appends go through** :meth:`Emulator.append`, so a control can drop one.
- **The framework calls** :meth:`Emulator.run_layer` and :meth:`Emulator.run_head`, never
  ``layer``/``head`` directly: they set the layer, the overrides and the planted faults,
  and return the output with its taps and the ops called.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..errors import BridgeError
from .manifest import CLASSES, Manifest

Overrides = dict[str, dict[int, int]]


@dataclass(frozen=True)
class OpDecl:
    """An op's declaration (:func:`op`)."""

    name: str
    cls: str
    dtype: str | None = None
    quantiser: str | None = None
    acc_bits: int | None = None
    order: str | None = None
    formula: str | None = None
    scale_bits: int | None = None
    linear: bool = False


def op(name: str, *, cls: str, dtype: str | None = None, quantiser: str | None = None,
       acc_bits: int | None = None, order: str | None = None, formula: str | None = None,
       scale_bits: int | None = None, linear: bool = False) -> Callable[[Any], Any]:
    """Declare an emulator method as op ``name`` of arithmetic class ``cls``. ``linear``:
    a matrix product whose outputs are rows (a target of ``swap_rows`` and ``scale_lsb``);
    ``scale_bits``: the mantissa width of its scales (what one LSB of a scale is)."""
    if cls not in CLASSES:
        raise BridgeError(f"op {name}: class {cls!r} is not one of {', '.join(CLASSES)}")
    if cls == "quantiser" and not quantiser:
        raise BridgeError(f"op {name}: a quantiser op names its quantiser")
    decl = OpDecl(name=name, cls=cls, dtype=dtype, quantiser=quantiser, acc_bits=acc_bits,
                  order=order, formula=formula, scale_bits=scale_bits, linear=linear)

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def call(self: Emulator, *args: Any, **kw: Any) -> Any:
            return self._call_op(decl, fn, args, kw)

        call.__op__ = decl  # type: ignore[attr-defined]
        return call

    return deco


@dataclass
class Tap:
    """A quantiser's codes and its pre-rounding value in code units, at one call."""

    quantiser: str
    codes: np.ndarray
    value: np.ndarray
    rounding: str
    qmax: int
    #: the zero point of each code (int64, the codes' shape); 0 for a symmetric rule
    zero_point: np.ndarray | None = None
    lo: int | None = None
    hi: int | None = None
    #: the values were injected by the framework (a rule test), not computed
    injected: bool = False

    def z(self) -> np.ndarray:
        return (np.zeros(self.codes.shape, dtype=np.int64) if self.zero_point is None
                else self.zero_point)


@dataclass
class Out:
    """What :meth:`Emulator.run_layer` / :meth:`Emulator.run_head` return."""

    value: np.ndarray
    taps: dict[str, Tap] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)


def rounded(v: np.ndarray, rounding: str) -> np.ndarray:
    """Round-to-nearest under ``rounding`` (``half_even`` or ``half_away``), as float64."""
    v = np.asarray(v, dtype=np.float64)
    if rounding == "half_even":
        return np.rint(v)
    if rounding == "half_away":
        return np.sign(v) * np.floor(np.abs(v) + 0.5)
    raise BridgeError(f"rounding {rounding!r}")


def round_codes(v: np.ndarray, rounding: str, qmax: int | None = None, *,
                lo: int | None = None, hi: int | None = None,
                z: np.ndarray | int = 0) -> np.ndarray:
    """``clamp(round(v) + z, lo, hi)`` as int64; with ``qmax`` only, ``[-qmax, qmax]``."""
    r = rounded(v, rounding)
    if lo is None:
        lo, hi = -int(qmax), int(qmax)
    zb = np.asarray(z, dtype=np.int64)
    zb = zb.reshape(zb.shape + (1,) * (r.ndim - zb.ndim)) if zb.ndim else zb
    return np.clip(r + zb, lo, hi).astype(np.int64)


def broadcast_z(z: np.ndarray | int, shape: tuple[int, ...]) -> np.ndarray:
    """A zero point (a scalar, or one per leading index) broadcast to the codes' shape."""
    zb = np.asarray(z, dtype=np.int64)
    if zb.ndim:
        zb = zb.reshape(zb.shape + (1,) * (len(shape) - zb.ndim))
    return np.broadcast_to(zb, shape).astype(np.int64)


class Emulator:
    """Base class of a study's emulator (module docstring)."""

    #: the declared ops, by name (collected from the class and its bases)
    OPS: ClassVar[dict[str, OpDecl]] = {}

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        ops: dict[str, OpDecl] = {}
        for klass in reversed(cls.__mro__):
            for v in vars(klass).values():
                decl = getattr(v, "__op__", None)
                if isinstance(decl, OpDecl):
                    ops[decl.name] = decl
        cls.OPS = ops

    def __init__(self, manifest: Manifest) -> None:
        self.manifest = manifest
        self._layer: int | None = None
        self._faults: list[Any] = []
        self._overrides: Overrides = {}
        self._taps: dict[str, Tap] = {}
        self._calls: dict[str, int] = {}
        #: quantiser -> (values, zero point) the framework injects (rule tests)
        self._inject: dict[str, tuple[np.ndarray, int]] = {}
        #: op name -> declaration fields this instance changes (per configuration)
        self.op_config: dict[str, dict[str, Any]] = {}

    def configure_op(self, name: str, **fields: Any) -> None:
        """Change op ``name``'s declaration for this instance (one class serving several
        configurations: another ``scale_bits``, another class)."""
        if name not in self.OPS:
            raise BridgeError(f"no op {name} is declared")
        bad = set(fields) - set(OpDecl.__dataclass_fields__) - {"name"}
        if bad or "name" in fields:
            raise BridgeError(f"op {name}: cannot configure {', '.join(sorted(bad or {'name'}))}")
        if "cls" in fields and fields["cls"] not in CLASSES:
            raise BridgeError(f"op {name}: class {fields['cls']!r}")
        self.op_config.setdefault(name, {}).update(fields)

    def decl(self, name: str) -> OpDecl:
        """Op ``name``'s declaration as this instance has it (:meth:`configure_op`)."""
        import dataclasses

        d = self.OPS[name]
        return dataclasses.replace(d, **self.op_config[name]) if name in self.op_config else d

    def decls(self) -> list[OpDecl]:
        return [self.decl(n) for n in self.OPS]

    # .. the protocol a study implements ...............................................

    def layer(self, ly: int, h_in: np.ndarray, history: np.ndarray, pos: int) -> np.ndarray:
        """The next block input from block input ``h_in`` of layer ``ly`` at position
        ``pos``, with this layer's K/V ``history`` (earlier positions' codes)."""
        raise NotImplementedError

    def head(self, h: np.ndarray) -> np.ndarray:
        """Logits from the final block input."""
        raise NotImplementedError

    def embed(self, token: int) -> np.ndarray | None:
        """Block input of layer 0 for ``token``; ``None`` when the emulator does not model
        it (the check of each step's input is then not made)."""
        return None

    # .. helpers the study's ops call ..................................................

    def codes(self, quantiser: str, v: np.ndarray,
              zero_point: np.ndarray | int | None = None) -> np.ndarray:
        """Integer codes ``clamp(round(v) + z, qmin, qmax)`` of ``v`` (code units, before
        the zero point) under the manifest's rule for ``quantiser``, with the tap recorded
        and any override applied (int64). ``zero_point``: the per-vector zero point (a
        scalar, or one per leading index of ``v``) of a rule whose zero point is a probe;
        a static rule's zero point is the manifest's."""
        q = self.manifest.quantisers.get(quantiser)
        if q is None:
            raise BridgeError(f"quantiser {quantiser!r} is not declared in the manifest")
        if quantiser in self._taps:
            raise BridgeError(f"quantiser {quantiser!r} called twice in one layer call")
        if q.zero_point_probe is not None:
            if zero_point is None:
                raise BridgeError(f"quantiser {quantiser!r}: its zero point is per vector "
                                  f"(probe {q.zero_point_probe}); pass zero_point=")
            z = np.asarray(zero_point, dtype=np.int64)
        else:
            if zero_point is not None and np.any(np.asarray(zero_point) != q.zero_point):
                raise BridgeError(f"quantiser {quantiser!r}: zero point {q.zero_point} is "
                                  "declared static; the emulator passed another")
            z = np.asarray(q.zero_point, dtype=np.int64)
        v = np.asarray(v)
        injected = quantiser in self._inject
        if injected:
            vi, zi = self._inject[quantiser]
            v = np.resize(np.asarray(vi, dtype=np.float64), v.shape)
            z = np.asarray(zi, dtype=np.int64)
        rounding = q.rounding
        for f in self._faults:
            rounding = f.rounding(quantiser, self._layer) or rounding
        c = round_codes(v, rounding, lo=q.lo, hi=q.hi, z=z)
        forced = self._overrides.get(quantiser)
        if forced:
            flat = c.reshape(-1)
            for i, code in forced.items():
                flat[int(i)] = int(code)
        self._taps[quantiser] = Tap(quantiser, c.copy(), np.array(v, dtype=np.float64),
                                    q.rounding, q.qmax, broadcast_z(z, c.shape), q.lo, q.hi,
                                    injected)
        return c

    def append(self, history: np.ndarray, new: np.ndarray) -> np.ndarray:
        """``history`` with this position's K/V codes ``new`` appended (or not, under a
        ``drop_append`` control)."""
        if any(f.drop(self._layer) for f in self._faults):
            return history
        return np.concatenate([history, np.asarray(new)[None].astype(history.dtype)], axis=0)

    # .. what the framework calls ......................................................

    def _call_op(self, decl: OpDecl, fn: Callable[..., Any], args: tuple[Any, ...],
                 kw: dict[str, Any]) -> Any:
        for f in self._faults:
            args = f.inputs(decl.name, self._layer, args)
        out = fn(self, *args, **kw)
        d = self.decl(decl.name) if decl.name in self.op_config else decl
        for f in self._faults:
            out = f.output(decl.name, self._layer, d, out)
        self._calls[decl.name] = self._calls.get(decl.name, 0) + 1
        return out

    def _enter(self, layer: int | None, overrides: Overrides | None,
               faults: Iterable[Any], inject: dict[str, tuple[np.ndarray, int]] | None = None
               ) -> None:
        self._inject = dict(inject or {})
        self._layer, self._faults = layer, list(faults)
        self._overrides = {k: dict(v) for k, v in (overrides or {}).items()}
        self._taps, self._calls = {}, {}

    def _leave(self, value: Any) -> Out:
        out = Out(np.asarray(value), self._taps, self._calls)
        self._layer, self._faults, self._overrides = None, [], {}
        self._taps, self._calls, self._inject = {}, {}, {}
        return out

    def run_layer(self, ly: int, h_in: np.ndarray, history: Any, pos: int, *,
                  overrides: Overrides | None = None, faults: Iterable[Any] = (),
                  inject: dict[str, tuple[np.ndarray, int]] | None = None) -> Out:
        """One layer call with its taps (the framework's entry point). ``history``: one
        array, or a dict of arrays by history probe when the manifest declares several."""
        self._enter(ly, overrides, faults, inject)
        try:
            for f in self._faults:
                pos = f.position(ly, pos)
            hist = ({k: np.asarray(v) for k, v in history.items()}
                    if isinstance(history, dict) else np.asarray(history))
            value = self.layer(ly, np.asarray(h_in), hist, int(pos))
        except BaseException:
            self._leave(None)
            raise
        return self._leave(value)

    def run_head(self, h: np.ndarray, *, faults: Iterable[Any] = (),
                 overrides: Overrides | None = None,
                 inject: dict[str, tuple[np.ndarray, int]] | None = None) -> Out:
        self._enter(None, overrides, faults, inject)
        try:
            value = self.head(np.asarray(h))
        except BaseException:
            self._leave(None)
            raise
        return self._leave(value)

    def run_embed(self, token: int) -> np.ndarray | None:
        self._enter(None, None, ())
        try:
            value = self.embed(int(token))
        finally:
            self._leave(None)
        return None if value is None else np.asarray(value)

    def layer_quantisers(self) -> list[str]:
        """The quantisers the declared ops round at."""
        return [d.quantiser for d in self.OPS.values() if d.quantiser]

    def append_dict(self, history: dict[str, np.ndarray],
                    new: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Several histories (one per history probe), each with this position's append."""
        return {k: self.append(history[k], new[k]) for k in history}


def load_class(spec: str, root: Path) -> tuple[type[Emulator], Path, str]:
    """The emulator class ``path/to/file.py:ClassName`` (relative to ``root``), its file
    and the file's sha256."""
    file_part, _, cls_name = spec.rpartition(":")
    path = (root / file_part).resolve()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise BridgeError(f"emulator {path}: {exc.strerror}") from None
    digest = hashlib.sha256(data).hexdigest()
    mod_name = f"_asp_system_emulator_{digest[:16]}"
    mod = sys.modules.get(mod_name)
    if mod is None:
        imp = importlib.util.spec_from_file_location(mod_name, path)
        if imp is None or imp.loader is None:
            raise BridgeError(f"emulator {path}: not a Python file")
        mod = importlib.util.module_from_spec(imp)
        sys.modules[mod_name] = mod
        try:
            imp.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
    cls = getattr(mod, cls_name, None)
    if not (isinstance(cls, type) and issubclass(cls, Emulator)):
        raise BridgeError(f"emulator {spec}: {cls_name} is not an Emulator subclass in "
                          f"{path}")
    return cls, path, digest


def load(manifest: Manifest) -> tuple[Emulator, str]:
    """The manifest's emulator, constructed on it, and its source's sha256."""
    cls, _, digest = load_class(manifest.emulator, manifest.root)
    return cls(manifest), digest


__all__ = ["Emulator", "OpDecl", "Out", "Tap", "broadcast_z", "load", "load_class", "op",
           "round_codes", "rounded"]
