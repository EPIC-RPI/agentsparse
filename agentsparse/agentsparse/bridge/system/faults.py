"""The fault library for negative controls (``docs/system-check.md``, "Negative controls").

A control plants one fault **in the emulator** and re-runs the check on the same run
directory: it costs CPU only, never another kernel run. A check that passes says nothing
until something wrong is shown to fail it; a control the check does not catch is a blind
spot of the check at its tolerance.

Faults are written ``name:key=value,...`` (a value may hold commas: ``rows=0,1``):

=====================================  ===============================================
``swap_rows:op=O,rows=A,B[,layer=L]``  two output rows of linear op ``O`` swapped (a lane
                                       or row mapping error)
``scale_lsb:op=O[,row=R][,layer=L]``   output row ``R`` (default 0) of op ``O`` scaled by
                                       one LSB of the op's scale format (its declared
                                       ``scale_bits``, else float32's 23)
``round_rule:Q=RULE[,layer=L]``        quantiser ``Q`` rounds with ``RULE`` (``half_even``
                                       or ``half_away``) instead of its declared rule
``drop_append[:layer=L]``              the layer's K/V append is missing when it attends
``shift_pos[:delta=D][,layer=L]``      the position is off by ``D`` (default 1)
``f64:op=O[,layer=L]``                 op ``O`` computed in float64 and cast back
=====================================  ===============================================

Without ``layer`` a fault applies at every layer. Each fault counts the times it changed
something (``applied``); a control that never applied is a gap of the check, not a
blind spot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import BridgeError

KINDS = ("swap_rows", "scale_lsb", "round_rule", "drop_append", "shift_pos", "f64")
ROUNDINGS = ("half_even", "half_away")


def _split(args: str) -> dict[str, str]:
    out: dict[str, str] = {}
    last = None
    for tok in [a for a in args.split(",") if a != ""]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
            last = k.strip()
        elif last is not None:
            out[last] += "," + tok.strip()
        else:
            raise BridgeError(f"fault argument {tok!r} has no key")
    return out


def _int(spec: str, d: dict[str, str], k: str, default: int | None = None) -> int | None:
    if k not in d:
        return default
    try:
        return int(d.pop(k))
    except ValueError:
        raise BridgeError(f"control {spec!r}: {k} must be an integer") from None


@dataclass
class Fault:
    """One planted fault (module docstring). ``applied`` counts its effects in a run."""

    spec: str
    kind: str
    op: str | None = None
    layer: int | None = None
    rows: tuple[int, int] | None = None
    row: int = 0
    quantiser: str | None = None
    rule: str | None = None
    delta: int = 1
    applied: int = field(default=0, compare=False)

    def at(self, layer: int | None) -> bool:
        return self.layer is None or layer == self.layer

    # .. the hooks the emulator calls ...................................................

    def inputs(self, op: str, layer: int | None, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if self.kind != "f64" or op != self.op or not self.at(layer):
            return args
        self.applied += 1
        return tuple(np.asarray(a, dtype=np.float64)
                     if isinstance(a, np.ndarray) and a.dtype == np.float32 else a
                     for a in args)

    def output(self, op: str, layer: int | None, decl: Any, out: Any) -> Any:
        if op != self.op or not self.at(layer):
            return out
        if self.kind == "f64":
            return _to_f32(out)
        if self.kind == "swap_rows":
            a, b = self.rows or (0, 1)
            y = np.array(out, copy=True)
            y[..., [a, b]] = y[..., [b, a]]
            self.applied += 1
            return y
        if self.kind == "scale_lsb":
            bits = getattr(decl, "scale_bits", None) or 23
            y = np.array(out, copy=True)
            if not np.issubdtype(y.dtype, np.floating):
                raise BridgeError(f"control {self.spec!r}: op {op} returns integers; "
                                  "scale_lsb scales a float output row")
            f = np.asarray(1.0 + 2.0 ** -bits, dtype=y.dtype)
            y[..., self.row] = y[..., self.row] * f
            self.applied += 1
            return y
        return out

    def rounding(self, quantiser: str, layer: int | None) -> str | None:
        if self.kind == "round_rule" and quantiser == self.quantiser and self.at(layer):
            self.applied += 1
            return self.rule
        return None

    def drop(self, layer: int | None) -> bool:
        if self.kind == "drop_append" and self.at(layer):
            self.applied += 1
            return True
        return False

    def position(self, layer: int | None, pos: int) -> int:
        if self.kind == "shift_pos" and self.at(layer):
            self.applied += 1
            return pos + self.delta
        return pos


def _to_f32(out: Any) -> Any:
    """An op's float64 result (array, scalar or a tuple of them) cast back to float32."""
    if isinstance(out, tuple):
        return tuple(_to_f32(o) for o in out)
    if isinstance(out, np.ndarray | np.floating) and np.asarray(out).dtype == np.float64:
        return np.asarray(out, dtype=np.float32) if isinstance(out, np.ndarray) else \
            np.float32(out)
    return out


def parse(spec: str) -> Fault:
    """A :class:`Fault` from its written form; :class:`BridgeError` names what is wrong."""
    name, _, args = spec.partition(":")
    name = name.strip()
    if name not in KINDS:
        raise BridgeError(f"control {spec!r}: unknown fault {name!r} (one of "
                          f"{', '.join(KINDS)})")
    d = _split(args)
    layer = _int(spec, d, "layer")
    f = Fault(spec=spec, kind=name, layer=layer)
    if name in ("swap_rows", "scale_lsb", "f64"):
        if "op" not in d:
            raise BridgeError(f"control {spec!r}: needs op=")
        f.op = d.pop("op")
    if name == "swap_rows":
        try:
            rows = tuple(int(x) for x in d.pop("rows", "").split(","))
        except ValueError:
            rows = ()
        if len(rows) != 2 or rows[0] == rows[1]:
            raise BridgeError(f"control {spec!r}: rows= names two different rows")
        f.rows = (rows[0], rows[1])
    elif name == "scale_lsb":
        f.row = _int(spec, d, "row", 0) or 0
    elif name == "shift_pos":
        f.delta = _int(spec, d, "delta", 1) or 0
        if f.delta == 0:
            raise BridgeError(f"control {spec!r}: delta must not be 0")
    elif name == "round_rule":
        if len(d) != 1:
            raise BridgeError(f"control {spec!r}: name one quantiser as QUANTISER=RULE")
        (q, rule), = d.items()
        d.clear()
        if rule not in ROUNDINGS:
            raise BridgeError(f"control {spec!r}: rule {rule!r} is not one of "
                              f"{', '.join(ROUNDINGS)}")
        f.quantiser, f.rule = q, rule
    if d:
        raise BridgeError(f"control {spec!r}: unknown argument(s) {', '.join(sorted(d))}")
    return f


def library(emulator: Any, manifest: Any) -> list[str]:
    """One control of each kind for ``--controls all``, on the emulator's own declared
    ops: the first linear op (``swap_rows``, ``scale_lsb``), the first quantiser with the
    other rounding rule, the first float32 op (``f64``), ``drop_append`` and
    ``shift_pos``."""
    decls = (emulator.decls() if hasattr(emulator, "decls")
             else list(getattr(emulator, "OPS", {}).values()))
    linear = next((d.name for d in decls if d.linear), None)
    f32 = next((d.name for d in decls if d.dtype == "float32"), None)
    out = []
    if linear:
        out += [f"swap_rows:op={linear},rows=0,1", f"scale_lsb:op={linear}"]
    for q in manifest.quantisers.values():
        other = "half_away" if q.rounding == "half_even" else "half_even"
        out.append(f"round_rule:{q.name}={other}")
        break
    out += ["drop_append", "shift_pos:delta=1"]
    if f32:
        out.append(f"f64:op={f32}")
    return out


__all__ = ["KINDS", "Fault", "library", "parse"]
