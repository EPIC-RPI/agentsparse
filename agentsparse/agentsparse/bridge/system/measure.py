"""Measuring the tolerances from run directories (``docs/system-check.md``, "Measuring the
tolerances"; ``asp bridge system measure``).

The procedure, per step and layer of each run, the emulator fed the kernel's own state as
in the teacher-forced check:

1. every observed quantiser's codes are forced to the kernel's (``overrides``), so the
   emulator's values downstream of a quantiser see the kernel's codes and only the local
   float error remains;
2. per quantiser with a ``values`` probe (the kernel's values before rounding, in code
   units): ``|kernel value - emulator value|``, its largest and its mean. The mean is the
   expected tie rate (an element whose value carries an error ``e`` flips with chance
   ``|e|``). Without a values probe the codes that differ (off by one) give the tie rate
   directly and their margins a lower bound on the error;
3. the block error of the next block input with every code forced (largest, and largest
   ulp distance);
4. the head: with the head's codes forced where dumped, the emulator's logits at the
   kernel's top-2 ids against the kernel's top-2 values where dumped; else the teacher-
   forced logit ties seen;
5. the top-2 margin, on the kernel's state, at each run's first free-running divergence.

The measurement file (``system-measure`` 1, JSON) names the emulator's digest and each run
by its ``run.json`` digest and workload, and gives the suggested declarations of the
documented factors (:data:`FACTORS`). A manifest cites it (``[system] measurement =
{file, sha256}``); a check whose cited measurement covers its declarations (every
declared bound at or above the measured value) reports its tolerances as measured.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import BridgeError
from . import freerun, rundir
from .manifest import Manifest
from .teacher import Driver
from .ties import flip_probability, upstream_delta
from .tolerance import block_error

FORMAT, VERSION = "system-measure", 1
#: a bias signature (module docstring) is looked for from this many values on
BIAS_MIN = 1000
#: ... a mean error at least this share of the largest: a constant shift dominates
BIAS_MEAN_MAX = 0.25
#: ... or a mean signed (or sign-following) error at least this share of the mean error,
SIGNED_SHARE = 0.5
#: ... while the error does not grow with the value: the smaller half of |v| shows at
#: least this share of the larger half's mean error (a scale error grows with |v|)
ADDITIVE = 0.5
#: class ceilings (docs/system-check.md, "Self-calibrated tolerances"): ulps an fp-basic
#: path may carry at its largest code, and an fp-basic block probe's ulp bound
CEIL_ULP = 4
#: suggested declaration = factor x measured value (docs/system-check.md, tinydec)
FACTORS = {"delta_code": 1.0, "tie_rate": 2.0, "block_rel": 2.2, "head_tie": 2.0,
           "logit_tie": 1.15}


def _open(path: str | Path, manifest: Manifest) -> rundir.RunDir:
    run = rundir.open_run(path)
    if run.status != "complete":
        raise BridgeError(f"run {run.path}: status {run.status}: not measured")
    errors, _ = rundir.problems(run, manifest)
    errors = [e for e in errors if "manifest_sha256 differs" not in e]
    if errors:
        raise BridgeError("; ".join(errors))
    return run


def measure(manifest: Manifest, emulator: Any, runs: list[str | Path],
            emulator_sha256: str) -> dict[str, Any]:
    """The measurement of ``runs`` (module docstring). Runs made under an earlier version
    of the manifest are accepted (their probes must still match it); each run's manifest
    digest is recorded."""
    q_acc: dict[str, dict[str, Any]] = {}
    blk = {"err_max": 0.0, "ulp_max": 0, "blocks": 0}
    head = {"err_max": None, "logit_ties": 0, "steps": 0}
    div_margins: list[float] = []
    run_docs = []
    vprobes = {p.quantiser: p for p in manifest.probes if p.role == "values"}
    for path in runs:
        run = _open(path, manifest)
        drv = Driver(manifest, emulator, run)
        if drv.block is None:
            raise BridgeError(f"run {run.path}: no block-input probe: nothing to measure")
        run_docs.append({"workload": run.workload, "steps": run.steps,
                         "kernel": run.kernel_identity(),
                         "kernel_digest": run.kernel_digest() or None,
                         "run_json_sha256": rundir.sha256_file(run.path / rundir.FILE),
                         "manifest_sha256": run.doc["manifest_sha256"]})
        values = {q: run.probe(p.name) for q, p in vprobes.items() if run.has(p.name)}
        for s in range(run.steps):
            for ly in range(manifest.layers):
                cards = {n: run.probe(n)[s, ly] for n in drv.observed}
                args = (ly, drv.block[s, ly], drv.history(s, ly), drv.P + s)
                # codes forced in the order the layer rounds them: the ties of each
                # quantiser are counted with every quantiser before it forced equal
                forced: dict[str, dict[int, int]] = {}
                out = emulator.run_layer(*args)
                ties: dict[str, tuple[int, float]] = {}
                for qn in list(out.taps):
                    obs = next((n for n, p in drv.observed.items() if p.quantiser == qn), None)
                    if obs is None:
                        continue
                    tap = out.taps[qn]
                    c = np.asarray(cards[obs]).reshape(-1).astype(np.int64)
                    d = np.flatnonzero(np.abs(c - tap.codes.reshape(-1)) == 1)
                    mg = 0.0
                    if d.size:
                        v = tap.value.reshape(-1)[d]
                        mg = float(np.max(np.abs(v - np.floor(v) - 0.5)))
                    ties[qn] = (int(d.size), mg)
                    if np.any(c != tap.codes.reshape(-1)):
                        forced[qn] = {i: int(x) for i, x in enumerate(c)}
                        out = emulator.run_layer(*args, overrides=forced)
                for qn, tap in out.taps.items():
                    a = q_acc.setdefault(qn, {"codes": 0, "ties": 0, "margin_max": 0.0,
                                              "err_sum": 0.0, "err_max": 0.0, "n_err": 0,
                                              "e": [], "v": []})
                    a["codes"] += int(tap.codes.size)
                    n_t, mg = ties.get(qn, (0, 0.0))
                    a["ties"] += n_t
                    a["margin_max"] = max(a["margin_max"], mg)
                    if qn in values and qn in out.taps:
                        ev = out.taps[qn].value.reshape(-1)
                        signed = (np.asarray(values[qn][s, ly], dtype=np.float64).reshape(-1)
                                  - ev)
                        dv = np.abs(signed)
                        a["e"].append(signed)
                        a["v"].append(ev)
                        a["err_sum"] += float(dv.sum())
                        a["err_max"] = max(a["err_max"], float(dv.max(initial=0.0)))
                        a["n_err"] += int(dv.size)
                e = block_error(drv.block[s, ly + 1], out.value)
                blk["err_max"] = max(blk["err_max"], e["inf_rel"])
                blk["ulp_max"] = max(blk["ulp_max"], int(e["ulp"]))
                blk["blocks"] += 1
            if "head_codes" in drv.roles:  # the head's quantiser, codes forced as above
                hp, harr = drv.roles["head_codes"]
                hq, hcard = hp.quantiser, np.asarray(harr[s]).reshape(-1).astype(np.int64)
                hin = drv.block[s, manifest.layers]
                o0 = emulator.run_head(hin)
                if hq in o0.taps:
                    tap = o0.taps[hq]
                    a = q_acc.setdefault(hq, {"codes": 0, "ties": 0, "margin_max": 0.0,
                                              "err_sum": 0.0, "err_max": 0.0, "n_err": 0,
                                              "e": [], "v": []})
                    a["codes"] += int(tap.codes.size)
                    dd = np.flatnonzero(np.abs(hcard - tap.codes.reshape(-1)) == 1)
                    a["ties"] += int(dd.size)
                    if dd.size:
                        vv = tap.value.reshape(-1)[dd]
                        a["margin_max"] = max(a["margin_max"], float(
                            np.max(np.abs(vv - np.floor(vv) - 0.5))))
                    hv = next((p for p in vprobes.values() if p.quantiser == hq
                               and p.index == ("step",) and run.has(p.name)), None)
                    if hv is not None:
                        o1 = emulator.run_head(hin, overrides={hq: {
                            i: int(c) for i, c in enumerate(hcard)}})
                        ev = o1.taps[hq].value.reshape(-1)
                        signed = np.asarray(run.probe(hv.name)[s], np.float64).reshape(-1) - ev
                        a["e"].append(signed)
                        a["v"].append(ev)
                        a["err_sum"] += float(np.abs(signed).sum())
                        a["err_max"] = max(a["err_max"], float(np.abs(signed).max(initial=0)))
                        a["n_err"] += int(signed.size)
            st = drv.judge_step(s)
            if st.token != "not checked":
                head["steps"] += 1
                head["logit_ties"] += st.token == "logit_tie"
            if "top2_ids" in drv.roles and "top2_values" in drv.roles:
                ids = [int(x) for x in drv.roles["top2_ids"][1][s]]
                vals = np.asarray(drv.roles["top2_values"][1][s], dtype=np.float64)
                lg = np.asarray(emulator.run_head(drv.block[s, manifest.layers]).value,
                                dtype=np.float64)
                if all(0 <= i < lg.size for i in ids):
                    err = float(np.max(np.abs(lg[ids] - vals)))
                    head["err_max"] = err if head["err_max"] is None else max(
                        head["err_max"], err)
        if drv.tokens is not None and "token_fed" not in drv.roles:
            try:
                toks, _ = freerun.decode(manifest, emulator, run.prompt_state(), run.steps)
            except BridgeError:
                toks = None
            if toks is not None:
                d = freerun.first_step_differing(drv.tokens, toks)
                if d is not None:
                    st = drv.judge_step(d)
                    if st.margin is not None:
                        div_margins.append(float(st.margin))
    quants = {}
    for qn, a in sorted(q_acc.items()):
        src = "values" if a["n_err"] else "ties"
        quants[qn] = {"codes": a["codes"], "ties": a["ties"],
                      "tie_rate": a["ties"] / a["codes"] if a["codes"] else 0.0,
                      "err_max": a["err_max"] if a["n_err"] else a["margin_max"],
                      "err_mean": a["err_sum"] / a["n_err"] if a["n_err"] else None,
                      "source": src, **bias_signature(a["e"], a["v"])}
    doc = {"format": FORMAT, "version": VERSION,
           "emulator": {"spec": manifest.emulator, "sha256": emulator_sha256},
           "manifest_name": manifest.name, "runs": run_docs, "quantisers": quants,
           "block": {**blk, "class": manifest.teacher("layer").cls
                     if manifest.teacher("layer") else None},
           "head": head, "divergence_margins": div_margins,
           "procedure": "docs/system-check.md, Measuring the tolerances"}
    doc["suggested"] = suggested(doc)
    return doc


def bias_signature(es: list[np.ndarray], vs: list[np.ndarray]) -> dict[str, Any]:
    """The bias statistics of a quantiser's signed errors ``e = kernel - emulator`` at the
    emulator's values ``v``, and the signature (``bias``, a reason or ``""``): a mean error
    near the largest (a constant shift dominates), or a one-sided or sign-following mean
    error that does not grow with ``|v|`` (an additive bias; a scale error, which grows with
    the value, is sign-following too and is not flagged)."""
    if not es:  # codes only: no signed error to look at
        return {"bias": "", "bias_checked": False}
    e, v = np.concatenate(es), np.concatenate(vs)
    a = np.abs(e)
    n, mean, mx = int(e.size), float(a.mean()) if e.size else 0.0, float(a.max(initial=0.0))
    out: dict[str, Any] = {"err_signed_mean": float(e.mean()) if n else 0.0,
                           "err_sign_following": float((e * np.sign(v)).mean()) if n else 0.0,
                           "bias": "", "bias_checked": n >= BIAS_MIN}
    if n < BIAS_MIN or mean == 0:
        return out
    order = np.argsort(np.abs(v), kind="stable")
    lo, hi = a[order[: n // 2]].mean(), a[order[n // 2:]].mean()
    additive = hi == 0 or lo >= ADDITIVE * hi
    out["err_small_large"] = float(lo / hi) if hi else 1.0
    if mean >= BIAS_MEAN_MAX * mx:
        out["bias"] = (f"mean error {mean:.3g} is {mean / mx:.0%} of the largest {mx:.3g} (a "
                       "constant shift)")
    elif additive and abs(out["err_signed_mean"]) >= SIGNED_SHARE * mean:
        out["bias"] = (f"one-sided: mean signed error {out['err_signed_mean']:.3g} of mean "
                       f"|error| {mean:.3g}, not growing with the value")
    elif additive and abs(out["err_sign_following"]) >= SIGNED_SHARE * mean:
        out["bias"] = (f"sign-following: mean error times sign(v) "
                       f"{out['err_sign_following']:.3g} of mean |error| {mean:.3g}, not "
                       "growing with the value")
    return out


def suggested(doc: dict[str, Any]) -> dict[str, Any]:
    """Declarations from a measurement by the documented factors (:data:`FACTORS`); none
    for a quantiser that shows a bias signature."""
    out: dict[str, Any] = {"quantisers": {}}
    for qn, q in doc["quantisers"].items():
        if q.get("bias"):
            out["quantisers"][qn] = {"withheld": f"bias signature: {q['bias']}"}
            continue
        rate = max(q["tie_rate"], q["err_mean"] if q["err_mean"] is not None else 0.0)
        out["quantisers"][qn] = {"delta_code": FACTORS["delta_code"] * q["err_max"],
                                 "tie_rate": FACTORS["tie_rate"] * rate}
    out["block_rel"] = FACTORS["block_rel"] * doc["block"]["err_max"]
    out["ulp"] = doc["block"]["ulp_max"]
    if doc["head"]["err_max"] is not None:
        out["head_tie"] = FACTORS["head_tie"] * doc["head"]["err_max"]
    if doc["divergence_margins"]:
        out["logit_tie"] = FACTORS["logit_tie"] * max(doc["divergence_margins"])
    return out


def write(doc: dict[str, Any], path: Path) -> str:
    """Write the measurement; its sha256 (what a manifest cites)."""
    data = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def coverage(manifest: Manifest, doc: dict[str, Any]) -> list[str]:
    """The declarations the measurement does not cover: a declared bound below the
    measured value, or a declaration the measurement holds no entry for (a declared
    quantiser it did not measure, the block probe, the head where ``head_tie`` is declared,
    the divergence margins where ``logit_tie`` is)."""
    tol, out = manifest.tolerance, []
    measured = doc.get("quantisers") or {}
    for qn in manifest.quantisers:
        if qn not in measured:
            out.append(f"{qn} not measured (no entry in the measurement)")
    lp0 = manifest.teacher("layer")
    if lp0 is not None and not (doc.get("block") or {}).get("blocks"):
        out.append("the block probe not measured (no block entry)")
    if tol.head_tie > 0 and (doc.get("head") or {}).get("err_max") is None:
        out.append(f"head_tie {tol.head_tie:g} not measured (no head error: the measured "
                   "runs dump no top-2 logits)")
    if tol.logit_tie > 0 and not doc.get("divergence_margins"):
        out.append(f"logit_tie {tol.logit_tie:g} not measured (no free-running divergence in "
                   "the measured runs)")
    for qn, q in doc.get("quantisers", {}).items():
        mq = manifest.quantisers.get(qn)
        if mq is None:
            continue
        if upstream_delta(mq, tol) < q["err_max"]:
            out.append(f"{qn} delta {upstream_delta(mq, tol):g} below the measured error "
                       f"{q['err_max']:.3g}")
        rate = max(q["tie_rate"], q["err_mean"] if q.get("err_mean") is not None else 0.0)
        if flip_probability(mq, tol) < rate:
            out.append(f"{qn} tie rate {flip_probability(mq, tol):g} below the measured "
                       f"{rate:.3g}")
    b = doc.get("block", {})
    lp = manifest.teacher("layer")
    if lp is not None and lp.cls == "fp-library" and tol.block_rel < b.get("err_max", 0):
        out.append(f"block_rel {tol.block_rel:g} below the measured {b['err_max']:.3g}")
    if lp is not None and lp.cls == "fp-basic" and tol.ulp < b.get("ulp_max", 0):
        out.append(f"ulp {tol.ulp} below the measured {b['ulp_max']}")
    h = doc.get("head", {})
    if h.get("err_max") is not None and tol.head_tie < h["err_max"]:
        out.append(f"head_tie {tol.head_tie:g} below the measured {h['err_max']:.3g}")
    dm = doc.get("divergence_margins") or []
    if dm and tol.logit_tie < max(dm):
        out.append(f"logit_tie {tol.logit_tie:g} below the largest measured divergence "
                   f"margin {max(dm):.3g}")
    return out


TOP = ("format", "emulator", "runs", "quantisers", "block", "head", "divergence_margins")


def _number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def malformed(doc: Any) -> str:
    """What makes ``doc`` not a measurement (``""``: it is one). Empty entries are allowed
    (a coverage gap, :func:`coverage`); a wrong type, a non-number or a missing key is
    not."""
    if not isinstance(doc, dict):
        return f"a {type(doc).__name__}, not an object"
    miss = [k for k in TOP if k not in doc]
    if miss:
        return "missing " + ", ".join(miss)
    if doc["format"] != FORMAT:
        return f"format {doc['format']!r}"
    if not isinstance(doc["emulator"], dict) or not isinstance(doc["runs"], list) or not all(
            isinstance(r, dict) for r in doc["runs"]):
        return "emulator is an object and runs a list of objects"
    if not isinstance(doc["quantisers"], dict):
        return "quantisers is an object"
    for qn, q in doc["quantisers"].items():
        if not isinstance(q, dict):
            return f"quantiser {qn} is an object"
        for k in ("codes", "ties", "tie_rate", "err_max"):
            if not _number(q.get(k)):
                return f"quantiser {qn}: {k} is not a number"
        if q.get("err_mean") is not None and not _number(q["err_mean"]):
            return f"quantiser {qn}: err_mean is not a number"
    b, h = doc["block"], doc["head"]
    if not isinstance(b, dict) or not isinstance(h, dict):
        return "block and head are objects"
    if b and not all(_number(b.get(k)) for k in ("err_max", "ulp_max", "blocks")):
        return "block: err_max, ulp_max and blocks are numbers"
    if h.get("err_max") is not None and not _number(h["err_max"]):
        return "head: err_max is not a number"
    dm = doc["divergence_margins"]
    if not isinstance(dm, list) or not all(_number(x) for x in dm):
        return "divergence_margins is a list of numbers"
    return ""


def ceilings(manifest: Manifest) -> list[str]:
    """The declarations above their class ceiling (docs/system-check.md, "Self-calibrated
    tolerances"): what the arithmetic class itself bounds, so that a declaration within it
    buys no slack a calibration could have widened. An ``exact`` upstream allows no error
    (``delta_code`` and ``tie_rate`` 0); an ``fp-basic`` one at most :data:`CEIL_ULP` ulp at
    the largest code; an ``fp-library`` one has no ceiling. The block probe: ``exact``
    none to declare, ``fp-basic`` at most :data:`CEIL_ULP` ulp, ``fp-library`` no ceiling;
    ``head_tie`` and ``logit_tie`` 0 (a bit-equal path has no logit tie)."""
    tol, out = manifest.tolerance, []
    for q in manifest.quantisers.values():
        d, r = upstream_delta(q, tol), flip_probability(q, tol)
        if q.upstream in ("exact", "quantiser"):
            cap = 0.0
        elif q.upstream == "fp-basic":
            cap = CEIL_ULP * 2.0 ** -23 * max(abs(q.lo), abs(q.hi))
        else:
            out.append(f"{q.name}: an fp-library upstream has no ceiling")
            continue
        if d > cap or r > cap:
            out.append(f"{q.name}: delta {d:g} / tie_rate {r:g} above the ceiling {cap:g} of "
                       f"its {q.upstream} upstream")
    lp = manifest.teacher("layer")
    if lp is not None and lp.cls == "fp-library":
        out.append("block: an fp-library probe has no ceiling")
    elif lp is not None and lp.cls == "fp-basic" and tol.ulp > CEIL_ULP:
        out.append(f"block: ulp {tol.ulp} above the ceiling {CEIL_ULP}")
    if tol.head_tie > 0:
        out.append(f"head_tie {tol.head_tie:g} above the ceiling 0")
    if tol.logit_tie > 0:
        out.append(f"logit_tie {tol.logit_tie:g} above the ceiling 0")
    return out


def tolerances_source(manifest: Manifest, emulator_sha256: str,
                      run_identity: str = "unidentified",
                      run_digest: str = "") -> dict[str, Any]:
    """Where the check's tolerances come from: the manifest's cited measurement, its
    digest, its emulator, whether it covers the declarations, and which kernel it was
    taken on. A measurement taken on the checked kernel (the same kernel digest, whatever
    the names; or a digest missing on either side: identity unverified) is a calibration
    of that kernel, not independent evidence:
    ``self_calibrated``, a soft verdict unless every declaration lies within its class
    ceiling (:func:`ceilings`)."""
    declared = {"measured": False, "text": "declared, not measured (no audit record or "
                "cited measurement backs them)", "problem": ""}
    cite = manifest.measurement
    if not cite:
        return declared
    f = manifest.root / cite["file"]
    try:
        data = f.read_bytes()
    except OSError as exc:
        return {**declared, "problem": f"the cited measurement {cite['file']}: "
                f"{exc.strerror or exc}"}
    sha = hashlib.sha256(data).hexdigest()
    if sha != cite["sha256"]:
        return {**declared, "problem": f"the cited measurement {cite['file']} has sha256 "
                f"{sha[:12]}, the manifest cites {cite['sha256'][:12]}"}
    try:
        doc = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise BridgeError(f"{cite['file']}: not a measurement (not JSON)") from None
    bad = malformed(doc)
    if bad:
        raise BridgeError(f"{cite['file']}: not a measurement ({bad})")
    if (doc.get("emulator") or {}).get("sha256") != emulator_sha256:
        return {**declared, "problem": f"the cited measurement {cite['file']} was made with "
                "another emulator (its digest differs)"}
    gaps = coverage(manifest, doc)
    if gaps:
        return {**declared, "problem": f"the cited measurement {cite['file']} does not cover "
                + "; ".join(gaps)}
    biased = [f"{qn} ({q['bias']})" for qn, q in sorted(doc["quantisers"].items())
              if q.get("bias")]
    if biased:
        return {**declared, "problem": f"the cited measurement {cite['file']} shows a bias "
                "signature at " + "; ".join(biased)}
    runs = doc.get("runs") or []
    n = len(runs)
    ids = sorted({str(r.get("kernel") or "unidentified") for r in runs})
    digests = {str(r.get("kernel_digest") or "") for r in runs}
    if run_digest and "" not in digests:
        self_cal = run_digest in digests
        why = "the same kernel digest as the run under check"
    else:
        self_cal = True
        why = ("identity unverified: " + ("the run under check" if not run_digest else
                                          "a measured run") + " declares no kernel digest")
    over = ceilings(manifest) if self_cal else []
    text = (f"calibrated on {n} runs of {', '.join(ids)} (declared in run.json; "
            f"{cite['file']}, sha256 {sha[:12]}); checked run: {run_identity} (declared "
            "in run.json)")
    if self_cal:
        text += (f": SELF-CALIBRATED ({why}"
                 + ("; declarations within their class ceilings)" if not over else
                    "; above the class ceilings: " + "; ".join(over) + ")"))
    return {"measured": not self_cal or not over, "problem": "", "file": cite["file"],
            "sha256": sha, "runs": n, "kernels": ids, "self_calibrated": self_cal,
            "soft": bool(self_cal and over), "above_ceilings": over, "text": text}


__all__ = ["CEIL_ULP", "FACTORS", "FORMAT", "bias_signature", "ceilings", "coverage",
           "measure", "suggested", "tolerances_source",
           "write"]
