"""The rounding rule at exact halves (``docs/system-check.md``, "The rounding rule").

The two round-to-nearest rules (``half_even``, ``half_away``) differ only at an exact
``k + 1/2``, which float data rarely hold: a run's own values seldom exercise the rule. Two
checks therefore feed exact halves through each declared quantiser on purpose, by the
emulator's injection hook (the framework replaces the values ``codes()`` would round with
a chosen vector, zero point 0):

- **the rule self-test** (always): the emulator's codes for the standard vector against
  the declared rule computed independently here (:func:`reference`). It says whether the
  emulator follows its declaration; it says nothing about the kernel.
- **the kernel's rule vectors** (when the run directory carries them, ``rules/<Q>.npz``
  with the values ``v`` fed and the kernel's ``codes``): the kernel's codes against the
  emulator's for the same values. They are the kernel's own report: they exercise the rule
  only when ``run.json`` declares them produced on the datapath
  (``rule_vectors_source = "datapath"``, not ``"model"``) and they hold exact halves of
  both parities.

The **standard vector** of a quantiser is ``k + 1/2`` for ``k`` from ``qmin`` to
``qmax - 1`` (at most :data:`MAX_HALVES`, spread evenly over the range, both parities kept);
a kernel's rule-vector mode feeds it (or any exact halves) with zero point 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .manifest import Quantiser

MAX_HALVES = 4096


def reference(v: np.ndarray, rounding: str, z: np.ndarray | int, lo: int,
              hi: int) -> np.ndarray:
    """``clamp(round(v) + z, lo, hi)`` under ``rounding``, written apart from the
    emulator's rounding (floor and fraction, no ``rint``)."""
    v = np.asarray(v, dtype=np.float64)
    f = np.floor(v)
    r = v - f
    if rounding == "half_even":
        up = (r > 0.5) | ((r == 0.5) & (np.mod(f, 2) != 0))
    elif rounding == "half_away":
        up = (r > 0.5) | ((r == 0.5) & (v > 0))
    else:
        raise ValueError(rounding)
    return np.clip(f + up + np.asarray(z, dtype=np.float64), lo, hi).astype(np.int64)


def standard_vector(q: Quantiser, size: int = MAX_HALVES) -> np.ndarray:
    """The exact halves between the quantiser's clamp bounds (module docstring)."""
    ks = np.arange(q.lo, q.hi, dtype=np.int64)
    if ks.size > size:
        pick = np.unique(np.linspace(0, ks.size - 1, size).round().astype(np.int64))
        ks = ks[pick]
    return ks.astype(np.float64) + 0.5


def _call(driver: Any, qn: str, chunk: np.ndarray, faults: list[Any]) -> np.ndarray | None:
    """The emulator's codes for ``chunk`` injected at ``qn`` (zero point 0), from a real
    layer call (or the head's) on the run's first step; ``None`` if ``qn`` is not reached."""
    emu, m = driver.emu, driver.m
    inject = {qn: (chunk, 0)}
    if driver.block is not None and driver.block.shape[0] > 0:
        out = emu.run_layer(0, driver.block[0, 0], driver.history(0, 0), driver.P,
                            faults=faults, inject=inject)
        if qn not in out.taps:
            out = emu.run_head(driver.block[0, m.layers], faults=faults, inject=inject)
        tap = out.taps.get(qn)
        if tap is not None:
            return tap.codes.reshape(-1)
    return None


def emulator_codes(driver: Any, qn: str, v: np.ndarray,
                   faults: list[Any] = ()) -> np.ndarray | None:
    """The emulator's codes for the values ``v`` at quantiser ``qn``, in chunks of the
    quantiser's own size."""
    first = _call(driver, qn, v, list(faults))
    if first is None:
        return None
    n = first.size
    out = []
    for i in range(0, v.size, n):
        chunk = v[i:i + n]
        c = _call(driver, qn, np.resize(chunk, n), list(faults))
        out.append(c[:chunk.size])
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def selftest(driver: Any, faults: list[Any] = ()) -> list[dict[str, Any]]:
    """The rule self-test of every declared quantiser (module docstring)."""
    res = []
    for q in driver.m.quantisers.values():
        v = standard_vector(q)
        e = emulator_codes(driver, q.name, v, faults)
        if e is None:
            res.append({"quantiser": q.name, "halves": 0, "differ": 0,
                        "status": "not reached"})
            continue
        ref = reference(v, q.rounding, 0, q.lo, q.hi)
        bad = int(np.count_nonzero(e != ref))
        res.append({"quantiser": q.name, "halves": int(v.size), "differ": bad,
                    "status": "agrees" if not bad else "DIFFERS"})
    return res


SOURCES = ("datapath", "model")


def parities(v: np.ndarray) -> tuple[int, int]:
    """Exact halves ``k + 1/2`` among ``v`` with ``k`` even, and with ``k`` odd: the two
    rules differ at one parity on each side of zero, so a vector exercises the rule only
    with both."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    h = v[np.abs(v - np.floor(v) - 0.5) == 0]
    k = np.floor(h).astype(np.int64)
    return int(np.count_nonzero(k % 2 == 0)), int(np.count_nonzero(k % 2 != 0))


def kernel_vectors(driver: Any, faults: list[Any] = ()) -> list[dict[str, Any]]:
    """The kernel's rule vectors (its own report) against the emulator's codes for the same
    values. A difference fails the run whatever produced the vector. A vector exercises
    the rule only when ``run.json`` declares it produced on the datapath
    (``rule_vectors_source = "datapath"``) and it holds exact halves of both parities and
    at least one compared code."""
    res = []
    source = str(driver.run.doc.get("rule_vectors_source") or "undeclared")
    for qn, (v, codes) in driver.run.rule_vectors().items():
        base = {"quantiser": qn, "source": source, "halves": 0, "values": 0, "differ": 0}
        if qn not in driver.m.quantisers:
            res.append({**base, "status": "not declared", "exercises": False})
            continue
        vf = np.asarray(v, dtype=np.float64).reshape(-1)
        e = emulator_codes(driver, qn, vf, faults)
        if e is None:
            res.append({**base, "status": "not reached", "exercises": False})
            continue
        k = np.asarray(codes, dtype=np.int64).reshape(-1)
        bad = int(np.count_nonzero(k != e)) if k.size == e.size else int(k.size)
        ev, od = parities(vf)
        status = ("DIFFER" if bad else "equal" if k.size and ev and od
                  else "not exercised")
        res.append({**base, "halves": ev + od, "even": ev, "odd": od, "values": int(k.size),
                    "differ": bad, "status": status,
                    "exercises": status == "equal" and source == "datapath"})
    return res


#: the tiers whose ok record of a unit may stand for the rounding rule (a simulation or
#: higher; the design browser's hardware-function tiers)
EVIDENCE_TIERS = ("sim_c", "cosim", "sim_rtl", "sim_gate", "fpga")


def resolve_evidence(manifest: Any, ev: str) -> dict[str, Any]:
    """A quantiser's declared ``rule_evidence`` looked up in the study's records: resolved
    when it is the id of an ok record of a unit at a simulation tier or higher
    (:data:`EVIDENCE_TIERS`); otherwise why not. A file digest is never resolved."""
    if ev.startswith("sha256:"):
        return {"resolved": False, "why": "a file digest, not resolved"}
    from agentsparse import study as _study
    from agentsparse.results import records

    try:
        root = _study.find_root(manifest.root)
    except _study.StudyError:
        return {"resolved": False, "why": "no study around the manifest to look it up in"}
    try:
        rows = records.load(root, check=False)
    except Exception as exc:  # a torn or unreadable records file: unresolved, never a crash
        return {"resolved": False, "why": f"the study's records are unreadable ({exc})"}
    rec = next((r for r in rows if r.get("id") == ev), None)
    if rec is None:
        return {"resolved": False, "why": "not in the study's records"}
    tier, unit = str(rec.get("tier") or ""), str(rec.get("unit") or "")
    if rec.get("ok") is not True:
        return {"resolved": False, "why": "the record is not ok"}
    if tier not in EVIDENCE_TIERS or not unit:
        return {"resolved": False, "why": f"the record's tier {tier or 'none'} is not a "
                "simulation or higher of a unit"}
    return {"resolved": True, "tier": tier, "unit": unit}


def summary(halves: dict[str, dict[str, int]], vectors: list[dict[str, Any]],
            quantisers: list[str], manifest: Any = None, tol: Any = None,
            evidence: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Per quantiser, how this run exercised the rounding rule at exact halves; ``soft``
    when it was not exercised at a quantiser with a tie limit of 0 (an exact path, where
    the rule decides the codes) and the manifest names no ``rule_evidence`` for it;
    ``declared`` when it names one that ``evidence`` (:func:`resolve_evidence`) does not
    resolve (a soft verdict too)."""
    from .ties import tie_limit

    by_vec = {r["quantiser"]: r for r in vectors}
    out = []
    for qn in quantisers:
        h = halves.get(qn, {"seen": 0, "observed": 0})
        q = manifest.quantisers.get(qn) if manifest is not None else None
        r = by_vec.get(qn)
        ex = False
        if r is not None and r["status"] in ("equal", "DIFFER", "not exercised"):
            how = (f"kernel-reported rule vector (produced by: {r['source']}, source "
                   "declared in run.json; "
                   f"{r.get('even', 0)} even and {r.get('odd', 0)} odd halves) "
                   + ("exercises it" if r["exercises"] else
                      "differs" if r["status"] == "DIFFER" else "does not exercise it"))
            ex = r["exercises"]
        else:
            how = ""
        if not ex and h["observed"]:
            how = (f"exercised by this run at {h['observed']} observed halves (codes "
                   "compared)" + (f"; {how}" if how else ""))
            ex = True
        ev = (evidence or {}).get(qn) or {"resolved": False, "why": "not looked up"}
        resolved = bool(not ex and q is not None and q.rule_evidence and ev["resolved"])
        if resolved:
            how = (f"covered by record {q.rule_evidence} (ok, tier {ev['tier']}, unit "
                   f"{ev['unit']}; found in the study's records)" + (f"; {how}" if how else ""))
        elif not ex and q is not None and q.rule_evidence:
            how = (f"covered by {q.rule_evidence} (declared; {ev['why']})"
                   + (f"; {how}" if how else ""))
        elif not ex:
            how = f"not exercised by this run ({h['seen']} halves seen)" + (
                f"; {how}" if how else "")
        exact = q is not None and tol is not None and tie_limit(q, tol) <= 0
        has_ev = q is not None and bool(q.rule_evidence)
        soft = not ex and exact and not has_ev
        declared = not ex and exact and has_ev and not resolved
        out.append({"quantiser": qn, "exercised": ex, "how": how, "soft": soft,
                    "declared": declared, "evidence_resolved": resolved,
                    "evidence": q.rule_evidence if q is not None else None, **h})
    return out


__all__ = ["EVIDENCE_TIERS", "MAX_HALVES", "SOURCES", "emulator_codes", "kernel_vectors",
           "parities", "reference", "resolve_evidence", "selftest", "standard_vector",
           "summary"]
