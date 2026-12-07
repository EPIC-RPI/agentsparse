"""The record of a system check (``docs/system-check.md``, "The record"; the record kind
is a proposal for the results contract, not adopted: ``docs/system-check.md``,
"Proposal for the results contract").

One record per run judged: ``link: function``, the executor's tier (``emulator`` ->
``model``, ``csim`` -> ``sim_c``, ``rtl`` -> ``sim_rtl``, ``card`` and ``host`` ->
``fpga``), ``unit`` the manifest's system name, ``workload`` the run's declared workload
(``run.json``), else the run directory's name.
``tools`` carry the marker ``system_check = "1"``, the rung (``1``: C simulation, ``3``:
another executor teacher-forced, ``4b``: two runs byte for byte) and the digests that
bind the check: ``manifest_sha256``, ``emulator_sha256``, ``audit_record`` (``none``
until the audit exists), ``layout_sha256``, ``plan_sha256``, ``images_sha256``,
``rundirs_sha256``, ``tolerance_rule``, ``controls_run``, ``system_verdict`` (the
verdict; since 2026-11-27); a card run also the identity
every card record carries. ``ok`` follows the verdict; a pass whose controls were not
all caught has ``ok: true`` and a note that starts ``SENSITIVITY NOT SHOWN:``; a check
that judged nothing is ``ok: false``. Every soft pass (exit 3) stays ``ok: true`` with its
verdict in the note, and :func:`soft_verdicts` reads them back for ``asp next``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..errors import BridgeError
from . import verdicts as V

MARK = "system_check"
TIERS = {"emulator": "model", "csim": "sim_c", "rtl": "sim_rtl", "card": "fpga",
         "host": "fpga"}
COUNTS = ("steps_checked", "steps_total", "blocks_checked", "blocks_exact", "blocks_clean",
          "blocks_tie", "blocks_failed", "ties", "ties_tap", "ties_search", "ties_expected_max",
          "exact_mismatches", "argmax_equal", "logit_ties", "tokens_failed",
          "controls", "controls_caught", "divergences", "divergences_explained",
          "divergences_not_judged", "ties_one_sided", "logit_ties_allowed",
          "declarations_loose", "forced_steps", "halves_seen", "halves_observed",
          "rule_vectors_checked", "rule_unexercised", "rule_unexercised_exact",
          "rule_declared_evidence",
          "first_divergence_step", "judgments", "probes_compared", "probes_equal")
RATIOS = ("block_err_median", "block_err_p95", "block_err_max", "weakest_control_err",
          "weakest_control_ulp",
          "divergence_margin_min", "divergence_explain_share")


def is_system_check(rec: dict[str, Any]) -> bool:
    return str((rec.get("tools") or {}).get(MARK, "")) == "1"


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def metrics_of(doc: dict[str, Any]) -> dict[str, Any]:
    m = doc["metrics"]
    out: dict[str, Any] = {}
    for k, v in m.items():
        if v is None:
            continue
        if isinstance(v, bool):
            out[k] = v
        elif k in COUNTS:
            out[k] = (int(v), "count")
        elif k in RATIOS:
            out[k] = (float(v), "1")
        elif k == "tie_margin_max":
            out[k] = (float(v), "codes")
        elif k == "guard_bytes_changed":
            out[k] = (int(v), "bytes")
    return out


def build(root: Path | None, doc: dict[str, Any], *, name: str,
          check_path: Path | None = None) -> dict[str, Any]:
    """The record of one check document (module docstring), validated, not written."""
    from agentsparse.results import records as rec_mod

    run = doc["inputs"]["run"]
    executor = str(run["executor"])
    tier = TIERS[executor]
    tools: dict[str, str] = {
        MARK: "1", "rung": str(doc["rung"]), "executor": executor,
        "manifest_sha256": doc["inputs"]["manifest"]["sha256"],
        "emulator_sha256": str((doc["inputs"].get("emulator") or {}).get("sha256", "none")),
        "audit_record": "none", "layout_sha256": "none", "plan_sha256": "none",
        "images_sha256": _digest(run.get("images") or {}),
        "rundirs_sha256": _digest([run["run_json_sha256"]] + (
            [doc["inputs"]["against"]["run_json_sha256"]] if "against" in doc["inputs"]
            else [])),
        "tolerance_rule": _digest(doc.get("tolerance") or {}),
        "controls_run": ",".join(c["control"] for c in doc.get("controls") or []) or "none",
        "kernel": str((run.get("kernel") or {}).get("name", "")),
        # the verdict itself, so a reader never parses it out of the note (whose leads
        # repeat names that may hold verdict words)
        V.VERDICT_TOOL: str(doc["verdict"]),
    }
    note_id = ""
    if tier == "fpga":
        from agentsparse.results.card_identity import simulator_refusal

        ident = run.get("identity") or {}
        if ident:
            tools.update({str(k): str(v) for k, v in ident.items()})
            tools["identity_read"] = "run"
        else:
            tools["identity_unverified"] = "run.json names no card identity"
            note_id = "IDENTITY UNVERIFIED (run.json names no card identity); "
        why = simulator_refusal(tier, tools)
        if why:
            raise BridgeError(f"system check of {run['path']}: {why}")
    verdict = str(doc["verdict"])
    pass_ = f"{V.PASS}, "
    if verdict.startswith(V.SUBSET):
        lead = (f"{V.SUBSET_LEAD} " + verdict.split("(", 1)[-1].split(")", 1)[0]
                + " checked; ")
    elif verdict.startswith(pass_ + V.LOOSE):
        lead = f"{V.LOOSE}: " + verdict.split(V.AT, 1)[-1].strip() + "; "
    elif verdict.startswith(pass_ + V.SENSITIVITY):
        lead = f"{V.SENSITIVITY}: " + verdict.split(V.FOR, 1)[-1].strip() + "; "
    elif verdict == V.NO_VERDICT:
        lead = "NOTHING JUDGED: no verdict, recorded as not ok; "
    else:
        lead = ""
    m = doc["metrics"]
    if V.SELF_CALIBRATED in verdict:
        lead = f"{V.SELF_CALIBRATED}: measured on the kernel under check; " + lead
    if m.get("rule_declared_evidence"):
        part = verdict.split(f"{V.RULE_DECLARED} {V.AT}", 1)[-1].split(";", 1)[0]
        lead = f"{V.RULE_DECLARED}: {part.strip()}; " + lead
    if m.get("rule_unexercised_exact"):
        part = verdict.split(f"{V.RULE_NOT_EXERCISED} {V.AT}", 1)[-1].split(";", 1)[0]
        lead = f"{V.RULE_NOT_EXERCISED}: {part.strip()}; " + lead
    if m.get("forced_steps"):
        lead = f"{V.FORCED}: {m['forced_steps']} of {m['steps_total']} steps; " + lead
    if doc["rung"] == "4b":
        body = (f"{V.BODIES[1]}: {m['probes_equal']} of "
                f"{m['probes_compared']} equal")
    else:
        body = (f"{V.BODIES[0]}{m['steps_checked']} steps: {m['blocks_exact']} "
                f"exact, {m['blocks_clean']} clean, {m['blocks_tie']} tie, "
                f"{m['blocks_failed']} failed blocks; {m['ties']} ties; controls "
                f"{m['controls_caught']} of {m['controls']} caught")
    src = str(doc.get("tolerances_source") or "declared, not measured")
    gaps = [str(g) for g in doc.get("gaps") or []] if doc.get("ok") else []
    note = (f"{note_id}{lead}{verdict}: {body}; emulator not audited (no audit record); "
            f"tolerances {src}"
            + ("; " + "; ".join(doc["failures"][:3]) if doc.get("failures") else "")
            # the gaps of a pass (exit 3), which a qualified verdict does not name
            + (f"; {V.GAPS_TAIL} " + "; ".join(gaps[:3])
               + (f"; and {len(gaps) - 3} more" if len(gaps) > 3 else "") if gaps else ""))
    artifacts: list[str] = []
    if check_path is not None:
        artifacts = [str(check_path)]
    kw: dict[str, Any] = {"unit": name}
    if root is None:
        kw |= {"study": name, "visibility": "private", "harness": "none"}
    return rec_mod.record(root, link="function", tier=tier, metrics=metrics_of(doc),
                          tools=tools, params={}, role="candidate",
                          estimated=tier == "model", ok=bool(doc["ok"]),
                          workload=str(run.get("workload") or Path(run["path"]).name),
                          artifacts=artifacts, note=note,
                          **kw)


# What would lift each soft verdict (exit 3; docs/system-check.md, "How a study reaches
# exit 0"). Its record stays ``ok: true`` with the verdict in its note;
# ``asp next`` lists each as a step that does not block. Keyed by the checker's own phrases
# (verdicts.SOFT), so a reworded verdict is read with it.
SOFT_VERDICTS: tuple[tuple[str, str], ...] = (
    (V.SUBSET,
     "check every step: run the check without --steps (or --steps all)"),
    (V.SENSITIVITY,
     "run the manifest's default controls (--controls default, the default) and see each "
     "one caught; a control the check does not catch is a fault it cannot see"),
    (V.LOOSE,
     "declare the tie rate of those quantisers near what the runs show (asp bridge system "
     "measure), or say why the declaration must stay wide"),
    (V.FORCED,
     "check a free-running run (the kernel fed its own tokens): a forced-token run cannot "
     "show the feedback path"),
    (V.RULE_NOT_EXERCISED,
     "exact halves of both parities in the run's codes, the kernel's rule vector produced "
     "on its datapath (rule_vectors_source = \"datapath\"), or a rule_evidence record "
     "the check finds in the study's records"),
    (V.RULE_DECLARED,
     "rule_evidence naming a record the check finds in the study's records (an ok unit "
     "record at a simulation tier or higher), not a file digest or an id it cannot find"),
    (V.SELF_CALIBRATED,
     "tolerances declared and not cited, cited from a measurement of another kernel's runs "
     "(another digest), or every declaration within its class ceiling"),
    (V.GAPS,
     "close each gap the check lists: dump the optional probe, make every control "
     "applicable, give a divergence what it needs to be judged, cite a measurement that "
     "covers the run"),
)
assert tuple(v for v, _ in SOFT_VERDICTS) == V.SOFT  # one list, the checker's


def soft_verdicts(rec: dict[str, Any]) -> list[tuple[str, str, str]]:
    """The soft verdicts an ok system-check record carries, as (verdict, detail, what
    would lift it) in :data:`SOFT_VERDICTS` order; ``[]`` for a plain pass, a failed or
    unjudged check, or another record. The verdict phrases are read from the note (it
    holds the check's verdict, :func:`build`), the details from the metrics where they
    are counted. A pass with gaps is listed whether its verdict names them (``PASS WITH
    GAPS``) or a qualifier came first (the note lists the gaps)."""
    if not is_system_check(rec) or not rec.get("ok"):
        return []
    note = str(rec.get("note") or "")
    m = rec.get("metrics") or {}

    def value(key: str) -> Any:
        v = m.get(key)
        return v.get("value") if isinstance(v, dict) else v

    def n(key: str) -> int | None:
        v = value(key)
        return int(v) if isinstance(v, int | float) and not isinstance(v, bool) else None

    verdict = V.of_record(rec)
    quals = V.split(verdict)  # the verdict's own qualifiers, phrase -> list
    gap_at = note.find(f"; {V.GAPS_TAIL} ")
    gaps = note[gap_at + len(f"; {V.GAPS_TAIL} "):] if gap_at >= 0 else ""
    sens = quals.get(V.SENSITIVITY, "")
    details = {
        V.SUBSET: (f"{n('steps_checked')} of {n('steps_total')} steps checked"
                   if n("steps_total") is not None else quals.get(V.SUBSET, "")),
        V.SENSITIVITY: (
            "no control was run" if n("controls") == 0 else
            f"{n('controls_caught')} of {n('controls')} controls caught"
            + (f"; not caught: {sens}" if sens else "")
            if n("controls") is not None else sens),
        V.LOOSE: quals.get(V.LOOSE, ""),
        V.FORCED: (f"{n('forced_steps')} of {n('steps_total')} steps forced"
                   if n("forced_steps") else quals.get(V.FORCED, "")),
        V.RULE_NOT_EXERCISED: quals.get(V.RULE_NOT_EXERCISED, ""),
        V.RULE_DECLARED: quals.get(V.RULE_DECLARED, ""),
        V.SELF_CALIBRATED: "measured on the kernel under check",
        V.GAPS: gaps,
    }
    present = {name: name in quals for name in V.SOFT}
    present[V.GAPS] = bool(gaps) or verdict == V.GAPS
    return [(name, details[name], lift) for name, lift in SOFT_VERDICTS if present[name]]


__all__ = ["MARK", "SOFT_VERDICTS", "TIERS", "build", "is_system_check", "metrics_of",
           "soft_verdicts"]
