"""One system check end to end, as ``asp bridge system check`` runs it
(``docs/system-check.md``).

:func:`check_run` judges one run directory: the run against the manifest (digests,
probes), the teacher-forced check of the chosen steps, the free-running divergence of its
tokens, the negative controls and the separation line; :func:`check_pair` compares two
run directories byte for byte. Both return an :class:`Outcome`: the verdict, the exit
code, the check document and the lines printed.

Verdicts and exit codes (``agentsparse/exits.py``): ``PASS`` (0); ``PASS ON A SUBSET
(steps a-b of N)`` when ``--steps`` left steps unchecked (3); ``PASS, SENSITIVITY NOT SHOWN
for: ...`` when a control was not caught or none ran (3: it never reads as a plain pass);
``PASS, DECLARATIONS LOOSE at: ...`` when a declared tie rate is ten times what the run
shows (3); ``PASS WITH GAPS`` when an optional probe is missing, a control could not be applied or a
divergence could not be judged (3); ``FAIL`` (1); ``NO VERDICT`` when nothing was judged
(1, ``ok: false``). The qualifiers combine (``PASS ON A SUBSET (...); SENSITIVITY NOT SHOWN
for: ...``).
A run that is not ``complete``, or whose digests do not match the manifest, is refused
(2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import exits

from ..errors import BridgeError
from . import controls as ctl_mod
from . import emulator as emu_mod
from . import freerun, measure, pair, rules, rundir
from . import ties as ties_mod
from . import verdicts as V
from .manifest import Manifest
from .teacher import Driver, parse_steps


@dataclass
class Outcome:
    verdict: str
    ok: bool
    exit: int
    doc: dict[str, Any]
    lines: list[str] = field(default_factory=list)



def clamp_reach(manifest: Any, reach: dict[str, list[int]]) -> list[dict[str, Any]]:
    """Per quantiser and bound, whether the emulator's codes reached the declared clamp:
    a bound the data never reach is not checked by them (a wrong bound there passes)."""
    out = []
    for qn, (lo, hi) in sorted(reach.items()):
        q = manifest.quantisers.get(qn)
        if q is None:
            continue
        out.append({"quantiser": qn, "bound": "lower", "limit": int(q.lo), "seen": lo,
                    "reached": lo <= q.lo})
        out.append({"quantiser": qn, "bound": "upper", "limit": int(q.hi), "seen": hi,
                    "reached": hi >= q.hi})
    return out

def _fmt(x: float | None) -> str:
    return "n/a" if x is None else ("0" if x == 0 else f"{x:.3g}")


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
    return v[k]


def subset_text(checked: list[int], total: int) -> str:
    """``steps a-b of N`` for a contiguous subset, else ``k of N steps``."""
    c = sorted(set(checked))
    if c and c == list(range(c[0], c[-1] + 1)):
        return f"steps {c[0]}-{c[-1]} of {total}" if len(c) > 1 else f"step {c[0]} of {total}"
    return f"{len(c)} of {total} steps"


def open_checked(manifest: Manifest, path: str | Path) -> tuple[rundir.RunDir, list[str]]:
    """The run directory, refused (:class:`BridgeError`) when it cannot be judged; its
    gaps."""
    run = rundir.open_run(path)
    if run.status != "complete":
        why = run.doc.get("error") or "no error text"
        raise BridgeError(f"run {run.path}: status {run.status} ({why}): a run that did not "
                          "complete is not judged")
    errors, gaps = rundir.problems(run, manifest)
    if errors:
        raise BridgeError("; ".join(errors))
    return run, gaps


def _forced_steps(driver: Driver, steps: int) -> int:
    """Steps fed a token other than the kernel's own previous output that ``run.json``
    declares forced (``forced_tokens``); an undeclared one is a failure of its step."""
    if "token_fed" not in driver.roles or not driver.forced_decl:
        return 0
    n = 0
    for s in range(steps):
        try:
            n += s in driver.forced_decl and driver.token_in(s) != driver.own_token(s)
        except BridgeError:
            return 0
    return n


def check_run(manifest: Manifest, path: str | Path, *, emulator: Any = None,
              steps: str | None = None, controls: str = "default") -> Outcome:
    """Rungs 1 and 3 (teacher-forced) and 4 (free-running) on one run directory."""
    run, gaps = open_checked(manifest, path)
    # the emulator's source digest; an emulator constructed by the caller (an API user's
    # own parameters) is named as such in the document
    emu_sha = rundir.sha256_file(manifest.root / manifest.emulator.rpartition(":")[0])
    emu = emulator if emulator is not None else emu_mod.load(manifest)[0]
    driver = Driver(manifest, emu, run)
    tol = manifest.tolerance
    step_list = parse_steps(steps, run.steps)
    div, emu_tokens = None, None
    fr_gap = ""
    forced_all = _forced_steps(driver, run.steps)
    if forced_all:  # teacher-forced on the kernel: its own tokens were not fed back
        fr_gap = (f"free-running: not compared (a forced-token run: {forced_all} of "
                  f"{run.steps} steps were fed a token other than the kernel's own output)")
    elif driver.tokens is not None:
        try:
            emu_tokens, emu_margins = freerun.decode(manifest, emu, run.prompt_state(),
                                                     run.steps)
        except BridgeError as exc:
            fr_gap = f"free-running: {exc}"
        else:
            d = freerun.first_step_differing(driver.tokens, emu_tokens)
            if d is not None and d not in step_list:
                step_list = sorted([*step_list, d])
    if fr_gap and not forced_all:  # a forced-token run says so in its verdict instead
        gaps.append(fr_gap)
    if driver.forced_decl and "token_fed" not in driver.roles:
        gaps.append("the run declares forced tokens but dumps no token_fed probe: what was "
                    "fed is unknown")
    res = driver.check(step_list)
    if emu_tokens is not None:
        div = freerun.divergence(driver.tokens, emu_tokens, emu_margins, res, tol.logit_tie)
    margins = [s.margin for s in res.steps if s.margin is not None]
    # how often a divergence would be explained in this run: the share of checked steps
    # whose top-2 margin on the kernel's state is below logit_tie
    explain_share = (sum(1 for x in margins if x < tol.logit_tie) / len(margins)
                     if margins else None)
    loose = [b for b in res.budgets if b["loose"]]
    gaps += res.gaps
    which = ctl_mod.specs(controls, driver)
    ctls = [ctl_mod.run(driver, step_list, s, res) for s in which]
    sep = ctl_mod.separation(res, ctls, driver.lp.cls if driver.lp else "fp-library", tol)
    failures = res.failures()
    selftest = rules.selftest(driver)
    vectors = rules.kernel_vectors(driver)
    for r in selftest:
        if r["status"] == "DIFFERS":
            failures.append(f"the emulator rounds {r['quantiser']} against its declared rule "
                            f"at exact halves ({r['differ']} of {r['halves']} codes; rule "
                            "self-test)")
    for r in vectors:
        if r["status"] == "DIFFER":
            failures.append(f"{ties_mod.RULE_AT_HALF} at {r['quantiser']}: {r['differ']} of "
                            f"{r['values']} codes of the kernel's rule vector differ from the "
                            "emulator's")
    rule_summary = rules.summary(res.halves(), vectors, sorted(
        q for q in manifest.quantisers if any(r["quantiser"] == q and r["status"] != "not "
                                              "reached" for r in selftest)), manifest, tol,
        {q.name: rules.resolve_evidence(manifest, q.rule_evidence)
         for q in manifest.quantisers.values() if q.rule_evidence})
    rule_soft = [r["quantiser"] for r in rule_summary if r["soft"]]
    rule_declared = [r["quantiser"] for r in rule_summary if r["declared"]]
    clamp = clamp_reach(manifest, res.reach())
    measured = measure.tolerances_source(manifest, emu_sha, run.kernel_identity(),
                                         run.kernel_digest())
    if measured.get("problem"):
        gaps.append(f"tolerances: {measured['problem']}")
    if div is not None and not div.explained:
        if div.judged:
            failures.append(f"free-running divergence at step {div.step} unexplained: "
                            f"{div.why}")
        else:
            gaps.append(f"free-running divergence at step {div.step}: {div.why}")
    gaps += [f"control {c.spec} not applied: {c.reason}" for c in ctls
             if c.status == "not applied"]
    blind = [c.spec for c in ctls if c.status == "not caught"]
    subset = sorted(set(res.steps_checked)) != list(range(run.steps))
    if res.judged == 0:
        verdict, ok, code = V.NO_VERDICT, False, exits.FAILED
    elif failures:
        verdict, ok, code = V.FAIL, False, exits.FAILED
    else:
        ok = True
        quals = []
        if subset:
            quals.append(V.qualifier(V.SUBSET, subset_text(res.steps_checked, run.steps)))
        if blind or not ctls:
            quals.append(V.qualifier(V.SENSITIVITY, ", ".join(blind) if blind
                                     else "no control was run", lead=V.FOR))
        if loose:
            quals.append(V.qualifier(V.LOOSE, ", ".join(b["quantiser"] for b in loose),
                                     lead=V.AT))
        if forced_all:
            quals.append(V.qualifier(V.FORCED, f"{forced_all} of {run.steps} steps"))
        if rule_soft:
            quals.append(V.qualifier(V.RULE_NOT_EXERCISED, ", ".join(rule_soft), lead=V.AT))
        if rule_declared:
            quals.append(V.qualifier(V.RULE_DECLARED, ", ".join(rule_declared), lead=V.AT))
        if measured.get("soft"):
            quals.append(V.SELF_CALIBRATED)
        if quals:
            verdict = "; ".join(quals)
            if not subset:
                verdict = f"{V.PASS}, " + verdict
            code = exits.GAPS
        elif gaps:
            verdict, code = V.GAPS, exits.GAPS
        else:
            verdict, code = V.PASS, exits.OK
    errs = [b.err["inf_rel"] for b in res.blocks if b.verdict != "fail"]
    ties = res.ties
    metrics = {
        "steps_checked": len(res.steps_checked), "steps_total": run.steps,
        "subset": subset, "blocks_checked": len(res.blocks),
        "blocks_exact": res.count("exact"), "blocks_clean": res.count("clean"),
        "blocks_tie": res.count("tie"), "blocks_failed": res.count("fail"),
        "ties": len(ties), "ties_tap": sum(1 for t in ties if t.method == "tap"),
        "ties_search": sum(1 for t in ties if t.method == "search"),
        "tie_margin_max": max((t.margin for t in ties), default=0.0),
        "ties_expected_max": sum(b["bound"] for b in res.budgets),
        "ties_one_sided": sum(1 for b in res.budgets if b["one_sided"]),
        "exact_mismatches": len(res.defects) + sum(1 for s in res.steps
                                                   if s.input == "differs"),
        "argmax_equal": sum(1 for s in res.steps if s.token == "equal"),
        "logit_ties": sum(1 for s in res.steps if s.token == "logit_tie"),
        "logit_ties_allowed": res.logit_budget.get("bound"),
        "declarations_loose": len(loose), "tolerances_measured": bool(measured["measured"]),
        "forced_steps": forced_all,
        "halves_seen": sum(h["seen"] for h in res.halves().values()),
        "halves_observed": sum(h["observed"] for h in res.halves().values()),
        "rule_vectors_checked": sum(1 for r in vectors if r["exercises"]),
        "rule_unexercised": sum(1 for r in rule_summary if not r["exercised"]),
        "rule_unexercised_exact": len(rule_soft),
        "rule_declared_evidence": len(rule_declared),
        "divergence_explain_share": explain_share,
        "tokens_failed": sum(1 for s in res.steps if s.token == "fail"),
        "guard_bytes_changed": sum(res.guards.values()),
        "block_err_median": _pct(errs, 0.5), "block_err_p95": _pct(errs, 0.95),
        "block_err_max": max(errs, default=0.0),
        "controls": len(ctls), "controls_caught": sum(1 for c in ctls if c.status == "caught"),
        "weakest_control_err": sep["weakest_control_rel"],  # relative, as in format 1
        "weakest_control_ulp": sep["weakest_control_ulp"],
        "bit_exact": bool(res.blocks) and all(b.verdict == "exact" for b in res.blocks)
        and not failures and not ties,
        "divergences": 0 if div is None else 1,
        "divergences_explained": 0 if div is None or not div.explained else 1,
        "divergences_not_judged": 0 if div is None or div.judged else 1,
        "first_divergence_step": None if div is None else div.step,
        "divergence_margin_min": None if div is None else div.margin_card_state,
        "judgments": res.judged,
    }
    doc = {
        "format": "system-check", "version": 1, "rung": "1" if run.executor == "csim" else "3",
        "verdict": verdict, "ok": ok, "exit": code, "failures": failures, "gaps": gaps,
        "inputs": {
            "manifest": {"path": str(manifest.path), "sha256": manifest.sha256},
            "emulator": {"spec": manifest.emulator, "sha256": emu_sha,
                         "constructed_by_caller": emulator is not None,
                         "audit_record": None},
            "run": {"path": str(run.path), "executor": run.executor, "steps": run.steps,
                    "workload": run.workload,
                    "kernel": run.doc.get("kernel") or {}, "identity":
                    run.doc.get("identity") or {}, "run_json_sha256":
                    rundir.sha256_file(run.path / rundir.FILE), "files": run.files(),
                    "images": run.doc.get("images") or {}}},
        "tolerance": tol.as_dict(),
        "quantisers": {q.name: {"rounding": q.rounding, "qmax": q.qmax,
                                "eps_code": q.eps_code, "delta_code": q.delta_code,
                                "tie_rate": q.tie_rate, "upstream": q.upstream}
                       for q in manifest.quantisers.values()},
        "observed": sorted(driver.observed), "searched": list(driver.unobserved),
        "steps_checked": res.steps_checked,
        "blocks": [b.as_dict() for b in res.blocks],
        "ties": [t.as_dict() for t in ties],
        "defects": [d.as_dict() for d in res.defects],
        "steps": [s.as_dict() for s in res.steps],
        "rule_selftest": selftest, "rule_vectors": vectors, "rounding_rule": rule_summary,
        "clamp": clamp,
        "tolerances_measurement": measured,
        "guards": res.guards, "tie_budget": res.budgets, "logit_budget": res.logit_budget,
        "tolerances_source": measured["text"],
        "controls": [c.as_dict() for c in ctls], "separation": sep,
        "divergence": None if div is None else div.as_dict(),
        "metrics": metrics,
    }
    return Outcome(verdict, ok, code, doc, summary_lines(doc))


def summary_lines(doc: dict[str, Any]) -> list[str]:
    """What ``asp bridge system check`` prints for one run."""
    m, r = doc["metrics"], doc["inputs"]["run"]
    lines = [f"system check of {r['path']} ({r['executor']}, {r['steps']} steps; "
             f"{m['steps_checked']} checked" + (", A SUBSET" if m.get("subset") else "") + ")",
             f"  blocks: {m['blocks_checked']} checked: {m['blocks_exact']} exact, "
             f"{m['blocks_clean']} clean, {m['blocks_tie']} tie, {m['blocks_failed']} failed"]
    lines.append(f"  ties: {m['ties']} ({m['ties_tap']} by tap, {m['ties_search']} by "
                 f"search), largest margin {_fmt(m['tie_margin_max'])} code")
    for b in doc["tie_budget"]:
        if b["observed"] or not b["ok"]:
            fac = ("" if b["bound_factor"] is None else
                   f", {b['bound_factor']:.1f}x the expected {b['expected']:.3g}")
            lines.append(f"    {b['quantiser']}: {b['observed']} ties in {b['elements']} "
                         f"codes ({b['up']} up, {b['down']} down), at most {b['bound']} "
                         f"allowed{fac} (rate {b['rate']:.2g} against {b['expected_rate']:.2g}"
                         f" from {b['rate_source']}; tie limit {b['tie_limit']:.2g} code)"
                         + ("" if b["within"] else "  ** ABOVE THE BUDGET **")
                         + ("  ** ONE-SIDED **" if b["one_sided"] else ""))
    for b in doc["tie_budget"]:
        if b.get("loose"):
            lines.append(f"  DECLARATION LOOSE at {b['quantiser']}: observed {b['rate']:.2g} "
                         f"against declared {b['expected_rate']:.2g} (from "
                         f"{b['rate_source']}; expected {b['expected']:.3g} ties, "
                         f"{b['observed']} seen)")
    for d in doc["defects"][:3]:
        where = f"layer {d['layer']}" if d["layer"] is not None else "head"
        lines.append(f"  defect: step {d['step']} {where} {d['probe']}[{d['index']}]"
                     f": kernel {d['card']}, emulator {d['emulator']} ({d['why']})")
    fails = [b for b in doc["blocks"] if b["verdict"] == "fail"]
    for b in fails[:3]:
        lines.append(f"  FAIL step {b['step']} layer {b['layer']}: {b['failed']}: {b['why']}")
    lb = doc.get("logit_budget") or {}
    within = (f" within head_tie {lb['head_tie']:g}, at most {lb['bound']} allowed (rate "
              f"{lb['rate']:.2g} from {lb['rate_source']})" if lb else "")
    lines.append(f"  tokens: {m['argmax_equal']} argmax equal, {m['logit_ties']} logit "
                 f"tie(s){within}" + ("" if not lb or lb["within"] else
                                      "  ** ABOVE THE BUDGET **")
                 + f", {m['tokens_failed']} failed; guarded bytes changed "
                 f"{m['guard_bytes_changed']}")
    lines.append(f"  block error after ties: median {_fmt(m['block_err_median'])}, p95 "
                 f"{_fmt(m['block_err_p95'])}, max {_fmt(m['block_err_max'])}")
    for c in doc["controls"]:
        at = c["caught_at"] or {}
        where = (f" at step {at.get('step')} layer {at.get('layer')} ({at.get('probe')})"
                 if at else "")
        lines.append(f"  control {c['control']}: {c['status']}{where}, error "
                     f"{_fmt(c['error'])}" + (f" ({c['reason']})" if c["reason"] else ""))
    s = doc["separation"]
    lines.append(f"  separation ({s.get('class', 'fp-library')}, {s.get('unit', 'relative')}): "
                 f"clean {_fmt(s['clean_max'])}, rule {_fmt(s['rule'])}, "
                 f"weakest control {_fmt(s['weakest_control'])}"
                 + (f"  ** {s['flag']} **" if s["flag"] else ""))
    rr = doc.get("rounding_rule") or []
    if rr:
        lines.append("  rounding rule at exact halves: " + "; ".join(
            f"{x['quantiser']}: {x['how']}" for x in rr))
    cl = [x for x in doc.get("clamp") or [] if not x["reached"]]
    if cl:
        lines.append("  clamp: " + "; ".join(
            f"{x['quantiser']}: {x['bound']} bound not reached "
            f"({'largest' if x['bound'] == 'upper' else 'smallest'} code seen {x['seen']} "
            f"of {x['limit']})" for x in cl))
    dv = doc["divergence"]
    if dv is None and m.get("forced_steps"):
        lines.append(f"  free-running: not compared (a forced-token run: {m['forced_steps']} "
                     f"of {r['steps']} steps fed a token other than the kernel's own)")
    elif dv is None:
        lines.append(f"  free-running: tokens equal over {r['steps']} steps"
                     if m["judgments"] else "  free-running: not compared")
    else:
        state = ("explained" if dv["explained"] else
                 "UNEXPLAINED" if dv.get("judged", True) else "not judged")
        share = m.get("divergence_explain_share")
        weak = (f"; a margin this small occurs at {100 * share:.0f} % of this run's checked "
                "steps, so this explanation is weak evidence" if dv["explained"] and
                share is not None else "")
        lines.append(f"  free-running: first divergence at step {dv['step']} (kernel "
                     f"{dv['card']}, emulator {dv['emulator']}): {state}: {dv['why']}{weak}")
    for g in doc["gaps"]:
        lines.append(f"  gap: {g}")
    for f in doc["failures"]:
        lines.append(f"  failure: {f}")
    if "tolerances_source" in doc:
        lines.append(f"  tolerances: {doc['tolerances_source']}")
    lines.append(f"VERDICT: {doc['verdict']}")
    return lines


def check_pair(manifest: Manifest, a: str | Path, b: str | Path) -> Outcome:
    """Rung 4b: two runs of the same plan on two builds, byte for byte."""
    ra, _ = open_checked(manifest, a)
    rb, _ = open_checked(manifest, b)
    out = pair.compare(manifest, ra, rb)
    ok = out["bit_exact"]
    verdict = V.PASS if ok else V.FAIL
    code = exits.OK if ok else exits.FAILED
    metrics = {"probes_compared": out["probes_compared"], "probes_equal": out["probes_equal"],
               "bit_exact": ok, "judgments": out["probes_compared"]}
    doc = {"format": "system-check", "version": 1, "rung": "4b", "verdict": verdict, "ok": ok,
           "exit": code, "failures": [f"{d['probe']} {d['index']}: {d['why']}"
                                      for d in out["differences"]], "gaps": [],
           "inputs": {"manifest": {"path": str(manifest.path), "sha256": manifest.sha256},
                      "run": {"path": str(ra.path), "executor": ra.executor,
                              "steps": ra.steps, "kernel": ra.doc.get("kernel") or {},
                              "identity": ra.doc.get("identity") or {},
                              "run_json_sha256": rundir.sha256_file(ra.path / rundir.FILE),
                              "files": ra.files(), "images": ra.doc.get("images") or {}},
                      "against": {"path": str(rb.path), "executor": rb.executor,
                                  "kernel": rb.doc.get("kernel") or {},
                                  "identity": rb.doc.get("identity") or {},
                                  "run_json_sha256": rundir.sha256_file(rb.path / rundir.FILE),
                                  "files": rb.files()}},
           "tolerance": manifest.tolerance.as_dict(), "pair": out, "metrics": metrics}
    lines = [f"system check, pair: {ra.path} against {rb.path}",
             f"  {out['probes_equal']} of {out['probes_compared']} probes and guarded "
             "regions byte-equal"]
    lines += [f"  differs: {d['probe']} at {d['index']}: {d['why']}"
              for d in out["differences"][:5]]
    lines.append(f"VERDICT: {verdict}")
    return Outcome(verdict, ok, code, doc, lines)


__all__ = ["Outcome", "check_pair", "check_run", "open_checked", "summary_lines"]
