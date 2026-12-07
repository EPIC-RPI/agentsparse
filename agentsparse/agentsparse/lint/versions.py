"""Findings under a rule newer than the framework a study was on (hardware-style.md, "Rule
versions").

Lint follows the installed framework, and a framework update that adds or tightens a rule
can stop a study whose RTL did not change. Fix-forward is the rule: the study fixes the
finding or waives it with a reason. What this module adds is that such a stop is never
silent: when a study's findings fall under a rule that arrived or was tightened after the
framework the study was on, the report says which rule, in which style version, against
which reference, and the two ways out.

The reference is the study's pin (``[study] framework`` in study.toml) or, for a study that
pins none, the framework its last passing ``asp regress`` ran on (``flow.framework.last_pass``,
the build directory's ``regress_passed.json`` or the newest ok ``sim_rtl`` record). Its
style version is the version line of ``docs/contracts/hardware-style.md`` at that commit,
read with git from the framework checkout; when git cannot read it the report says so and
names the version each rule was last tightened in. The rule versions are the data of
:data:`.rules.VERSIONS`.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch

from . import rules
from .report import LintReport, _rule_key

REPO = Path(__file__).resolve().parents[2]  # the directory holding agentsparse/ and docs/
CONTRACT = "docs/contracts/hardware-style.md"
_VERSION_LINE = re.compile(r"^Version\s+(\d+\.\d+)", re.MULTILINE)


def style_version_of(text: str) -> str | None:
    """The version on the contract's version line (``Version 1.3 (...)`` -> ``"1.3"``)."""
    m = _VERSION_LINE.search(text)
    return m.group(1) if m else None


def style_version_at(commit: str) -> str | None:
    """The style contract's version at framework ``commit``; None when git cannot say (not
    a checkout, an unknown commit, no contract file there)."""
    if not commit or not re.fullmatch(r"[0-9A-Za-z._/-]+", commit):
        return None
    # ``./``: the path from this checkout's directory, which is the repository's root in
    # the framework's own repository and agentsparse/ in one that holds it with others
    r = launch.git(["show", f"{commit}:./{CONTRACT}"], cwd=REPO)
    return style_version_of(str(r.stdout)) if r.ok else None


@dataclass
class Reference:
    kind: str  # "pin" or "last pass"
    commit: str
    style: str | None  # None: the version at the commit could not be read
    where: str  # how the report names it

    def describe(self) -> str:
        style = f"style {self.style}" if self.style else "style version not readable"
        return f"{self.where}, {style}"


def reference(st: Any) -> Reference | None:
    """The framework the study was on: its pin, else its last passing regression's
    framework commit; None when it has neither (every finding is then the study's own)."""
    pin = str((st.raw.get("study") or {}).get("framework") or "").strip()
    if pin:
        return Reference("pin", pin, style_version_at(pin),
                         f"this study's pin (study.toml [study] framework = \"{pin}\")")
    from agentsparse import results
    from agentsparse.flow import framework

    try:
        rows = results.active(results.load(st.root))
    except (OSError, ValueError):
        rows = []
    last = framework.last_pass(st.root, rows)
    if not last:
        return None
    commit = framework.split(last.get("package", ""))[1]
    if not commit:
        return None
    return Reference("last pass", commit, style_version_at(commit),
                     f"the framework this study last passed asp regress on ({commit}, "
                     f"--through {last.get('through', '?')}; the study pins none)")


def annotate(report: LintReport, st: Any) -> None:
    """Fill ``report.newer_rules`` (and ``report.reference``) for the unwaived findings
    whose rule arrived or was tightened after the study's reference framework."""
    counts = Counter(v.rule for v in report.unwaived)
    if not counts:
        return
    ref = reference(st)
    if ref is None:  # no pin, no passing regression with a framework commit: say so
        report.newer_rules = [{"rule": rid, "findings": n,
                               "changes": [list(rules.last_change(rid))], "known": False}
                              for rid, n in sorted(counts.items(), key=lambda kv: _rule_key(kv[0]))]
        report.reference = {"kind": "none", "commit": None, "style": None,
                            "where": "no reference version"}
        return
    if ref.style is not None and rules.version_key(ref.style) >= rules.version_key(
            rules.STYLE_VERSION):
        return
    out = []
    for rid, n in sorted(counts.items(), key=lambda kv: _rule_key(kv[0])):
        if ref.style is None:
            entries = [rules.last_change(rid)]
        else:
            entries = rules.newer_than(rid, ref.style)
        if entries:
            out.append({"rule": rid, "findings": n, "changes": [list(e) for e in entries],
                        "known": ref.style is not None})
    report.newer_rules = out
    report.reference = {"kind": ref.kind, "commit": ref.commit, "style": ref.style,
                        "where": ref.where}


def lines(report: LintReport) -> list[str]:
    """What ``asp lint`` prints for ``report.newer_rules`` (empty when there are none)."""
    ref = report.reference
    if not report.newer_rules or not ref:
        return []
    style = f"style {ref['style']}" if ref["style"] else None
    if ref["kind"] == "none":
        which = ", ".join(f"{e['rule']} ({e['findings']}, last tightened in style "
                          f"{e['changes'][-1][0]})" for e in report.newer_rules)
        return [f"newer rule?: no reference version for this study (no [study] framework pin, "
                f"and no passing asp regress with a framework commit): lint cannot tell whether "
                f"these rules are newer than the study: {which}. Pin the framework (study.toml "
                "[study] framework) or re-run asp regress; fix-forward is the rule: fix the RTL, "
                "or waive the rule for the file in study.toml [style] waivers with a reason; "
                "hardware-style.md, \"Rule versions\""]
    out = []
    for e in report.newer_rules:
        rid, n = e["rule"], e["findings"]
        changes = "; ".join(
            (f"entered in style {v}" if what.startswith("the rule") else
             f"was tightened in style {v} ({what})") for v, what in e["changes"])
        if e["known"]:
            head = (f"newer rule: {rid} ({n} finding(s)) {changes}, after {ref['where']}, "
                    f"{style}; these findings may come from the rule, not from a change "
                    "in the RTL.")
        else:
            head = (f"newer rule?: {rid} ({n} finding(s)) {changes}; the style version at "
                    f"{ref['where']} could not be read (git), so whether the rule is "
                    "newer than that is not known.")
        out.append(head + f" Fix-forward is the rule: fix the RTL (records that depend on "
                          f"it go stale), or waive {rid} for the file in study.toml [style] "
                          "waivers with a reason (the dossier prints it); hardware-style.md, "
                          "\"Rule versions\"")
    return out


def summary_clause(report: LintReport) -> str:
    """The summary line's part: ``; 3 under rules newer than ... (S7 1.3)``."""
    ref = report.reference
    if not report.newer_rules or not ref:
        return ""
    n = sum(e["findings"] for e in report.newer_rules)
    if ref["kind"] == "none":
        return (f"; {n} under rules lint cannot date against this study (no reference "
                "version): see above")
    which = ", ".join(f"{e['rule']} {e['changes'][-1][0]}" for e in report.newer_rules)
    whose = "the study's pin" if ref["kind"] == "pin" else "its last passing regression"
    maybe = "" if all(e["known"] for e in report.newer_rules) else " (perhaps)"
    return (f"; {n} under rules newer than {whose} {ref['commit']}{maybe} ({which}): "
            "fix or waive, see above")
