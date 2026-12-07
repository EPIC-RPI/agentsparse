"""The agreement check: golden model and policy on the same quantized inputs (``bridge.md``).

A study with a policy counterpart has ``model/check_agreement.py`` (template:
``agentsparse/bridge/data/check_agreement.py``). ``asp regress`` runs it after the golden
tests with the replay request in the environment; the script compares the golden model's
selection and output with the capture's ``selected`` and ``output_int`` and ends with
``sys.exit(agreement.finish(result))``. The driver reads the report the script leaves in
``ASP_AGREEMENT_REPORT`` and records it (``link: function``, ``tier: model``, metrics
``agree``, ``vectors``, ``mismatches``).

A **baseline** run standing for a candidate point (``asp regress --role baseline --set
K=704 --replay <capture at k=704>``: the baseline point runs, its records carry the
candidate's parameters) gets those candidate parameters in ``ASP_STANDS_FOR`` (a JSON
list, one entry per candidate point; :func:`stands_for`). The capture's policy then
describes the *candidate*, not the baseline, so :func:`start` compares the policy
configuration and the capture spec's shared parameters with the candidate point and
reports a **skip** either way, saying which: the capture is that candidate's job (its
reference ``selected`` / ``output_int`` is the policy's, so the baseline's own function
is checked against its golden model on the capture's inputs by the simulation step), or
it is not (taken at another point, so it is not a valid input for this baseline). A
capture taken without a policy (or with ``identity``) is the unshaped job and is compared
as usual. Never ``ok: false`` for a baseline merely because it is not the policy
(bridge.md, "Agreement").

Ties: a selection compares as a *set* of column indices (the policy stores them ascending;
a unit may emit them in any order). A mismatching vector is classified as *tie-only* when
every index in the difference has exactly the boundary magnitude (the k-th largest
``|x|``): the two sides then implement different tie rules, which is a finding to state,
not noise. The contract's rule for a stated tie rule is ``low_index``: among equal
magnitudes the lower index is kept.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.hwtools import launch

from .capture import load
from .replay import Replay, open_replay, request

ENV_REPORT = "ASP_AGREEMENT_REPORT"
ENV_STANDS_FOR = "ASP_STANDS_FOR"
NO_POLICY = (None, "", "identity", "none")
REFERENCES = ("selected", "output_int")
MAX_EXAMPLES = 5


def boundary(x: np.ndarray, k: int) -> dict[str, int]:
    """Tie structure at the top-k boundary of one vector: the boundary magnitude, how many
    inputs have it, and how many slots are left for them."""
    a = np.abs(np.asarray(x, dtype=np.int64))
    if k >= a.size:
        return {"magnitude": int(a.min(initial=0)), "candidates": 0, "slots": 0}
    m = int(np.sort(a)[::-1][k - 1])
    above = int((a > m).sum())
    return {"magnitude": m, "candidates": int((a == m).sum()), "slots": k - above}


@dataclass
class Result:
    """Running tally of one agreement check."""

    tie_rule: str
    capture: str = ""
    workload: str = ""
    vectors: int = 0
    mismatches: int = 0
    checks: dict[str, dict[str, int]] = field(default_factory=dict)
    examples: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    tied_vectors: int = 0
    _bad: set[int] = field(default_factory=set, repr=False)

    def _tally(self, name: str, ok: bool, *, tie_only: bool = False) -> None:
        c = self.checks.setdefault(name, {"compared": 0, "mismatches": 0, "tie_only": 0})
        c["compared"] += 1
        if not ok:
            c["mismatches"] += 1
            c["tie_only"] += int(tie_only)

    def _fail(self, index: int, what: dict[str, Any]) -> None:
        if index not in self._bad:
            self._bad.add(index)
            self.mismatches += 1
        if len(self.examples) < MAX_EXAMPLES:
            self.examples.append({"index": index, **what})

    def selection(self, index: int, golden: Any, reference: Any, x: Any) -> bool:
        """Compare one vector's selected index sets; ``x`` is the quantized input."""
        g = np.unique(np.asarray(golden, dtype=np.int64))
        r = np.unique(np.asarray(reference, dtype=np.int64))
        b = boundary(x, len(r))
        if b["candidates"] > b["slots"]:
            self.tied_vectors += 1
        if g.shape == r.shape and np.array_equal(g, r):
            self._tally("selected", True)
            return True
        only_g = np.setdiff1d(g, r)
        only_r = np.setdiff1d(r, g)
        mags = np.abs(np.asarray(x, dtype=np.int64))[np.concatenate([only_g, only_r])]
        tie_only = len(g) == len(r) and bool(mags.size) and bool(np.all(mags == b["magnitude"]))
        self._tally("selected", False, tie_only=tie_only)
        self._fail(index, {"check": "selected", "golden_only": only_g[:8].tolist(),
                           "reference_only": only_r[:8].tolist(), "tie_only": tie_only,
                           "boundary": b})
        return False

    def values(self, index: int, name: str, golden: Any, reference: Any) -> bool:
        """Compare one vector's integer outputs exactly."""
        g = np.asarray(golden, dtype=np.int64)
        r = np.asarray(reference, dtype=np.int64)
        ok = g.shape == r.shape and np.array_equal(g, r)
        self._tally(name, ok)
        if not ok:
            where = (int(np.argmax(g != r)) if g.shape == r.shape else None)
            self._fail(index, {"check": name, "first_element": where,
                               "golden": None if where is None else int(g[where]),
                               "reference": None if where is None else int(r[where])})
        return ok

    def vector(self) -> None:
        """Count one vector as compared (call once per vector)."""
        self.vectors += 1

    @property
    def agree(self) -> bool:
        return self.vectors > 0 and self.mismatches == 0 and not self.problems

    def report(self) -> dict[str, Any]:
        return {"status": "pass" if self.agree else "fail", "agree": self.agree,
                "vectors": self.vectors, "mismatches": self.mismatches,
                "checks": self.checks, "tie_rule": self.tie_rule,
                "tied_vectors": self.tied_vectors, "capture": self.capture,
                "workload": self.workload, "problems": self.problems,
                "examples": self.examples}


def start(params: dict[str, Any], *, tie_rule: str, rows: int | None = None,
          need: tuple[str, ...] = REFERENCES) -> tuple[Replay | None, Result | None]:
    """Open the requested capture for an agreement script. Returns ``(None, None)`` after
    reporting a skip when there is nothing to check (no replay requested, or the capture
    has none of ``need``). Policy configuration fields that ``params`` names
    (case-insensitively: ``k`` against ``K``) and spec disagreements become problems.
    ``params`` are the point's effective parameters: the capture's policy configuration
    and the shared parameters of the spec it was taken with are compared with them, not
    with spec.json, so ``asp regress --set K=1408 --replay <capture at k=1408>`` agrees
    (bridge.md, "Agreement"); ``asp bridge check`` stays the strict comparison."""
    if request() is None:
        skip("no capture given (asp regress --replay PATH, or ASP_REPLAY)")
        return None, None
    req = request()
    cap = load(req.path) if req is not None else None
    if cap is not None and not any(n in cap.arrays for n in need):
        skip(f"capture {cap.name} has no policy reference ({', '.join(need)})")
        return None, None
    cands = stands_for()
    if cands is not None and cap is not None:
        policy = cap.policy or {}
        if policy.get("name") not in NO_POLICY:
            skip(_baseline_reason(cap, cands))
            return None, None
        # an unshaped capture is the baseline's job too: compared as usual, the capture
        # spec's shared parameters against the candidate point it stands for
        params_for_spec = min(cands, key=lambda c: len(_point_problems(cap, c)))
        rp = open_replay(rows=rows, params=params_for_spec)
    else:
        rp = open_replay(rows=rows, params=params)
    res = Result(tie_rule=tie_rule, capture=rp.name, workload=rp.workload)
    res.problems.extend(rp.spec_problems)
    res.problems.extend(p.replace("but the point has", "but this point has")
                        for p in _policy_problems(rp.capture, params))
    return rp, res


def stands_for(environ: dict[str, str] | None = None) -> list[dict[str, Any]] | None:
    """The candidate points a baseline run stands for (``ASP_STANDS_FOR``, set by
    ``asp regress --role baseline`` / ``asp sweep``), or ``None`` for an ordinary run."""
    raw = (os.environ if environ is None else environ).get(ENV_STANDS_FOR, "").strip()
    if not raw:
        return None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return None
    pts = val if isinstance(val, list) else [val]
    return [p for p in pts if isinstance(p, dict)] or None


def _policy_problems(cap: Any, params: dict[str, Any]) -> list[str]:
    policy = cap.policy or {}
    out = []
    for fname, value in sorted((policy.get("config") or {}).items()):
        key = next((p for p in params if p.lower() == fname.lower()), None)
        if key is not None and params[key] != value:
            out.append(f"capture policy {policy.get('name')} {fname}={value!r} but the "
                       f"point has {key}={params[key]!r}")
    return out


def _point_problems(cap: Any, params: dict[str, Any]) -> list[str]:
    """Policy configuration and capture-spec parameters against one point."""
    from .spec import check_spec
    from .spec import spec as study_spec

    out = _policy_problems(cap, params)
    try:
        sp = study_spec()
    except ValueError:
        sp = None
    if sp is not None:
        out += [p for p in check_spec(cap, sp, policy=False, params=params)
                if p.startswith("params.")]
    return out


def _baseline_reason(cap: Any, cands: list[dict[str, Any]]) -> str:
    policy = cap.policy or {}
    cfg = ", ".join(f"{k}={v!r}" for k, v in sorted((policy.get("config") or {}).items()))
    what = f"capture {cap.name} was taken with policy {policy.get('name')} ({cfg})"
    named = {k.lower() for k in (policy.get("config") or {})}

    def point(c: dict[str, Any]) -> str:
        keys = [k for k in c if k.lower() in named] or list(c)[:3]
        return ", ".join(f"{k}={c[k]!r}" for k in keys)

    for c in cands:
        if not _point_problems(cap, c):
            return (f"baseline run standing for the candidate point {point(c)}: {what}, "
                    "which matches that point, so its reference (selected, output_int) is "
                    "the candidate's, not this baseline's; the baseline's own function is "
                    "checked against its golden model on the capture's inputs by the "
                    "simulation step")
    probs = "; ".join(_point_problems(cap, cands[0]))
    return (f"NOT a valid input for this baseline: {what}, but the candidate point it "
            f"stands for is {point(cands[0])} ({probs}); replay a capture of that point, or "
            "run the baseline with --set naming the capture's point")


def _write(report: dict[str, Any]) -> None:
    path = os.environ.get(ENV_REPORT)
    if path:
        Path(path).write_text(json.dumps(report, indent=1) + "\n")


def skip(reason: str) -> int:
    """Report that there was nothing to check; exit code 0."""
    _write({"status": "skip", "reason": reason})
    print(f"agreement SKIPPED: {reason}")
    return 0


def finish(res: Result) -> int:
    """Print the summary, leave the report for the driver; the script's exit code."""
    rep = res.report()
    _write(rep)
    sel = res.checks.get("selected", {})
    parts = [f"{name} {c['compared'] - c['mismatches']}/{c['compared']}"
             for name, c in res.checks.items()]
    print(f"agreement {'PASS' if res.agree else 'FAIL'} on {res.workload}: {res.vectors} "
          f"vectors, {res.mismatches} mismatching ({', '.join(parts)}); tie rule: "
          f"{res.tie_rule}; {res.tied_vectors} vectors tie at the boundary")
    if sel.get("tie_only"):
        print(f"  {sel['tie_only']} selection mismatches are tie-only: the two sides break "
              "ties differently")
    for p in res.problems:
        print(f"  problem: {p}")
    for ex in res.examples:
        detail = {k: v for k, v in ex.items() if k != "index"}
        print(f"  vector {ex['index']}: {json.dumps(detail)}")
    return 0 if res.agree else 1


# ── driver side (called by asp regress) ─────────────────────────────────────────────────


def run_script(script: Path, root: Path, env: dict[str, str], build: Path,
               rec: Any) -> tuple[bool, str, str]:
    """Run ``model/check_agreement.py`` for ``asp regress`` and record its outcome.
    Returns ``(ok, note, log)``."""
    report_file = build / "agreement.json"
    report_file.unlink(missing_ok=True)  # a stale report must never vouch for this run
    env = {**env, ENV_REPORT: str(report_file)}
    proc = launch.python([str(script)], cwd=root, env=env, timeout=3600)
    log = proc.output if proc.ran else proc.why()
    (build / "agreement.log").write_text(log)
    try:
        rep = json.loads(report_file.read_text())
    except (OSError, json.JSONDecodeError):
        rep = None
    if rep is None:
        ok = proc.ok
        return ok, ("agreement check passed (no report; end the script with "
                    "sys.exit(agreement.finish(result)))" if ok
                    else "model/check_agreement.py failed"), log
    if rep.get("status") == "skip":
        return proc.ok, f"agreement skipped: {rep.get('reason')}", log
    agree = bool(rep.get("agree")) and proc.ok
    if rec is not None:
        rec.add(link="function", tier="model", ok=agree,
                metrics={"agree": agree, "vectors": int(rep.get("vectors", 0)),
                         "mismatches": (int(rep.get("mismatches", 0)), "count")},
                tools={"python": sys.version.split()[0]},
                artifacts=[report_file, build / "agreement.log"],
                note=f"agreement with the policy; tie rule: {rep.get('tie_rule')}"
                + (f"; problems: {'; '.join(rep['problems'])}" if rep.get("problems") else ""))
    note = (f"agreement {'PASS' if agree else 'FAIL'}: {rep.get('vectors')} vectors, "
            f"{rep.get('mismatches')} mismatching")
    tie = (rep.get("checks") or {}).get("selected", {}).get("tie_only")
    if tie:
        note += f" ({tie} tie-only)"
    return agree, note, log
