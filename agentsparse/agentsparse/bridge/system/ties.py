"""Tie recognition, the tie budget and the direction test (``docs/system-check.md``, "Ties").

A **tie** is a code that differs by exactly one at an element whose emulator value ``v``
(in code units, before rounding) lies close enough to the rounding boundary between the
two codes (``k + 1/2`` for round-to-nearest) for the declared upstream error to have
moved it across: within the **tie limit** ``min(eps_code, tie_k * delta)``. ``delta`` is
the quantiser's declared upstream error in code units (``delta_code``, else the upstream
class's own bound: ``block_rel * qmax`` for ``fp-library``, ``ulp * 2**-23 * qmax`` for
``fp-basic``, 0 for ``exact``, where no tie can happen); ``eps_code`` is only an outer
bound. Anything else that differs is a **defect**: a difference of two or more, an
off-by-one farther from the boundary than the tie limit, or past the clamp.

- :func:`classify`: the differing codes of an observed quantiser (a tap or the K/V
  appends), split into ties and defects.
- :func:`candidates`: the elements of an unobserved quantiser that could flip, for the
  explanation search (within the tie limit, nearest the boundary first).
- :func:`budget`: the most ties a quantiser may show. An element whose value carries an
  error ``e`` flips when its fractional part lies within ``|e|`` of the boundary on the
  side the error points to: a chance of ``|e|`` for a uniform fractional part. The
  expected rate is therefore the mean error in code units, at most ``delta``; a study
  that has measured it declares it as ``tie_rate``. The bound is the binomial quantile at
  the declared confidence over the codes checked. A declared rate whose expected count is
  :data:`LOOSE_FACTOR` times what the run shows (``(observed + 1) * 10 <= expected``) is
  flagged ``loose``: it buys slack a defect can use. For a correct declaration the chance
  of the flag is ``P(X <= expected / 10 - 1)``, below 1e-6 from an expected count of 20,
  and the flag cannot fire below an expected count of 10.
- :func:`direction`: genuine ties fall on both sides of the boundary about equally (the
  kernel's code above the emulator's as often as below). A systematic bias puts them on
  one side; above :data:`SIGN_MIN` ties a two-sided sign test below :data:`SIGN_ALPHA`
  fails the quantiser.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .manifest import Quantiser, Tolerance

FP32_EPS = 2.0 ** -23
#: the direction test applies from this many ties at one quantiser
SIGN_MIN = 10
#: ... and fails below this two-sided p-value (all of 11 on one side: p = 0.00098)
SIGN_ALPHA = 1e-3
#: a declared rate this many times above what the run shows is flagged as loose
LOOSE_FACTOR = 10


def margin(v: np.ndarray, qmax: int | None = None, *, lo: int | None = None,
           hi: int | None = None, z: np.ndarray | int = 0) -> np.ndarray:
    """Distance of ``v`` (code units, before the zero point ``z``) to its nearest rounding
    boundary (``k + 1/2``); infinite where the two codes either side of that boundary are
    not both within the clamp ``[lo, hi]`` (``[-qmax, qmax]`` when only ``qmax`` is
    given): no boundary separates two codes there."""
    v = np.asarray(v, dtype=np.float64)
    if lo is None:
        lo, hi = -int(qmax), int(qmax)
    m = np.abs((v - np.floor(v)) - 0.5)
    f = np.floor(v) + np.asarray(z, dtype=np.float64)
    return np.where((f >= lo) & (f + 1 <= hi), m, np.inf)


def sides(v: float) -> tuple[int, int]:
    """The two codes on either side of ``v``'s nearest boundary."""
    b = np.floor(v) + 0.5
    return int(np.floor(b)), int(np.floor(b)) + 1


@dataclass
class Tie:
    step: int
    layer: int
    quantiser: str
    index: int
    value: float
    margin: float
    card: int
    emulator: int
    method: str
    err_before: float | None = None
    err_after: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Defect:
    step: int
    layer: int | None
    probe: str
    index: int
    card: Any
    emulator: Any
    margin: float | None
    why: str

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["margin"] is not None and not np.isfinite(d["margin"]):
            d["margin"] = None
        return d


def upstream_delta(q: Quantiser, tol: Tolerance) -> float:
    """The declared upstream error bound of ``q``, in code units (module docstring)."""
    if q.delta_code is not None:
        return q.delta_code
    if q.upstream == "fp-library":
        return tol.block_rel * q.qmax
    if q.upstream == "fp-basic":
        return tol.ulp * FP32_EPS * q.qmax
    return 0.0


def tie_limit(q: Quantiser, tol: Tolerance) -> float:
    """How far from its boundary a differing code may lie and be a tie (module
    docstring): ``min(eps_code, tie_k * delta)``."""
    return min(q.eps_code, tol.tie_k * upstream_delta(q, tol))


def _flat_z(q: Quantiser, z: np.ndarray | int | None, size: int) -> np.ndarray:
    """Each code's zero point, flat (``z`` already broadcast to the codes, or a scalar)."""
    zz = np.asarray(q.zero_point if z is None else z, dtype=np.int64).reshape(-1)
    if zz.size == size:
        return zz
    return np.full(size, int(zz[0]) if zz.size else 0, dtype=np.int64)


#: the reason given for a code that differs at an exact half where no tie is possible
RULE_AT_HALF = "rounding rule differs at an exact half"


def classify(card: np.ndarray, emu: np.ndarray, value: np.ndarray, q: Quantiser,
             limit: float, *, step: int, layer: int, probe: str,
             z: np.ndarray | int | None = None) -> tuple[list[Tie], list[Defect]]:
    """The differing codes of one observed quantiser instance as ties and defects;
    ``limit``: the tie limit (:func:`tie_limit`); ``z``: the zero point of each code
    (default: the rule's static one). Also defects: a kernel code outside the declared
    clamp ``[qmin, qmax]``, wherever it is. With a tie limit of 0 (an exact upstream) no
    differing code is a tie; at an exact half the difference is the rounding rule's."""
    c = np.asarray(card).reshape(-1).astype(np.int64)
    e = np.asarray(emu).reshape(-1).astype(np.int64)
    v = np.asarray(value).reshape(-1)
    zf = _flat_z(q, z, c.size)
    ties: list[Tie] = []
    defects: list[Defect] = []
    for i in np.flatnonzero((c < q.lo) | (c > q.hi)):
        i = int(i)
        defects.append(Defect(step, layer, probe, i, int(c[i]), int(e[i]), None,
                              f"code {int(c[i])} outside the declared clamp "
                              f"[{q.lo}, {q.hi}]"))
    outside = {d.index for d in defects}
    for i in np.flatnonzero(c != e):
        i = int(i)
        if i in outside:
            continue
        zi = int(zf[i])
        mg = float(margin(v[i:i + 1], lo=q.lo, hi=q.hi, z=zi)[0])
        lo, hi = sides(float(v[i]))
        pair = {int(c[i]) - zi, int(e[i]) - zi}
        if abs(int(c[i]) - int(e[i])) != 1:
            why = f"differs by {int(c[i]) - int(e[i])} (a tie differs by 1)"
        elif limit <= 0 and mg == 0 and pair == {lo, hi}:
            why = f"{RULE_AT_HALF} (an exact upstream allows no tie)"
        elif limit <= 0:
            why = (f"off by one at margin {mg:.3g} code where the upstream is exact (tie "
                   "limit 0): no tie is possible" if np.isfinite(mg)
                   else "off by one past the clamp (no boundary)")
        elif not mg <= limit:
            why = (f"off by one at margin {mg:.3g} code, above the tie limit {limit:.3g} "
                   "(min of eps_code and tie_k times the declared upstream error)"
                   if np.isfinite(mg) else "off by one past the clamp (no boundary)")
        elif pair != {lo, hi}:
            why = "off by one, but not across the boundary nearest the emulator's value"
        else:
            ties.append(Tie(step, layer, q.name, i, float(v[i]), mg, int(c[i]), int(e[i]),
                            "tap"))
            continue
        defects.append(Defect(step, layer, probe, i, int(c[i]), int(e[i]),
                              mg if np.isfinite(mg) else None, why))
    return ties, defects


def candidates(codes: np.ndarray, value: np.ndarray, q: Quantiser, limit: float,
               exclude: set[int] = frozenset(),
               z: np.ndarray | int | None = None) -> list[tuple[float, int, int]]:
    """``(margin, index, flipped code)`` of the elements within the tie limit of a
    boundary, nearest first: the codes a tie could have moved (none at a limit of 0)."""
    c = np.asarray(codes).reshape(-1)
    v = np.asarray(value).reshape(-1)
    zf = _flat_z(q, z, c.size)
    m = margin(v, lo=q.lo, hi=q.hi, z=zf)
    out = []
    if limit <= 0:
        return out
    for i in np.flatnonzero(m <= limit):
        i = int(i)
        if i in exclude:
            continue
        lo, hi = sides(float(v[i]))
        here = int(c[i]) - int(zf[i])
        other = hi if here == lo else lo if here == hi else None
        if other is None or not q.lo <= other + int(zf[i]) <= q.hi:
            continue
        out.append((float(m[i]), i, other + int(zf[i])))
    out.sort()
    return out


def flip_probability(q: Quantiser, tol: Tolerance) -> float:
    """The expected ties per code: the declared ``tie_rate``, else the bound
    ``min(delta, eps_code)`` (module docstring)."""
    if q.tie_rate is not None:
        return float(q.tie_rate)
    return min(1.0, upstream_delta(q, tol), q.eps_code)


def sign_p(up: int, down: int) -> float:
    """Two-sided sign-test p-value of ``up`` against ``down`` (fair coin)."""
    n, k = up + down, min(up, down)
    if n == 0:
        return 1.0
    from math import comb

    tail = sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def direction(ties: list[Tie]) -> dict[str, Any]:
    """Up (the kernel's code above the emulator's) and down counts and the sign test
    (module docstring)."""
    up = sum(1 for t in ties if t.card > t.emulator)
    down = len(ties) - up
    p = sign_p(up, down)
    tested = len(ties) >= SIGN_MIN
    return {"up": up, "down": down, "sign_p": p, "sign_tested": tested,
            "one_sided": tested and p < SIGN_ALPHA}


def binom_quantile(n: int, p: float, conf: float) -> int:
    """The smallest ``k`` with ``P(X <= k) >= conf`` for ``X ~ Binomial(n, p)``."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    mean = n * p
    top = int(min(n, mean + 20.0 * np.sqrt(mean * (1 - p)) + 60))
    k = np.arange(1, top + 1, dtype=np.float64)
    steps = np.log(n - k + 1) - np.log(k) + np.log(p) - np.log1p(-p)
    lp = np.concatenate([[n * np.log1p(-p)], n * np.log1p(-p) + np.cumsum(steps)])
    w = np.exp(lp - lp.max())
    cdf = np.cumsum(w) / w.sum()
    return int(np.searchsorted(cdf, conf - 1e-12))


def budget(n: int, ties: list[Tie], q: Quantiser, tol: Tolerance) -> dict[str, Any]:
    """One quantiser's tie budget over ``n`` codes checked and the direction of its
    ``ties`` (module docstring). ``ok``: within the budget and not one-sided."""
    p = flip_probability(q, tol)
    bound = binom_quantile(n, p, tol.confidence)
    observed = len(ties)
    expected = n * p
    d = direction(ties)
    return {"quantiser": q.name, "elements": int(n), "observed": int(observed),
            "rate": (observed / n) if n else 0.0, "expected_rate": p,
            "rate_source": "tie_rate" if q.tie_rate is not None else "delta",
            "expected": expected, "bound": bound,
            "bound_factor": (bound / expected) if expected else None,
            "within": observed <= bound, **d,
            "loose": (observed + 1) * LOOSE_FACTOR <= expected,
            "ok": observed <= bound and not d["one_sided"],
            "upstream": q.upstream, "delta_code": upstream_delta(q, tol),
            "tie_limit": tie_limit(q, tol), "eps_code": q.eps_code}


__all__ = ["LOOSE_FACTOR", "RULE_AT_HALF", "SIGN_ALPHA", "SIGN_MIN", "Defect", "Tie",
           "binom_quantile", "budget", "candidates", "classify", "direction",
           "flip_probability", "margin", "sides", "sign_p", "tie_limit", "upstream_delta"]
