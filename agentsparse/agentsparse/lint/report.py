"""Violations and the lint report."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field


@dataclass
class Violation:
    file: str
    line: int
    rule: str
    message: str
    waived: bool = False
    waiver_reason: str = ""
    # an advisory finding (S16) is reported and may be waived, but never fails the lint
    advisory: bool = False

    def format(self) -> str:
        text = f"{self.file}:{self.line}: {self.rule} {self.message}"
        if self.waived:
            return f"{text}  [waived: {self.waiver_reason}]"
        return f"{text}  [advisory]" if self.advisory else text


@dataclass
class LintReport:
    root: str | None = None
    violations: list[Violation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    modules: int = 0  # SystemVerilog modules plus HLS stage functions checked
    golden_found: int = 0  # golden functions named and resolved
    walkthrough_sections: int = 0
    waivers: list[dict] = field(default_factory=list)
    tools: dict[str, str] = field(default_factory=dict)
    headers: dict[str, dict] = field(default_factory=dict)
    # rules that did not run (Verilator absent or broken, a file it could not read): the
    # lint passed with gaps (exit 3), never a clean pass
    gaps: list[str] = field(default_factory=list)
    # which rule set ran: "house" (every rule; a study or --files) or "foreign" (generated
    # or third-party RTL: parse, interface and protocol rules only; ``rules`` lists them)
    profile: str = "house"
    rules: list[str] = field(default_factory=list)
    # findings under a rule newer than the study's pin or last passing regression
    # (lint/versions.py, hardware-style.md "Rule versions"); they fail as any other
    newer_rules: list[dict] = field(default_factory=list)
    reference: dict | None = None

    @property
    def unwaived(self) -> list[Violation]:
        """The findings that fail the lint: not waived, not advisory."""
        return [v for v in self.violations if not v.waived and not v.advisory]

    @property
    def advisories(self) -> list[Violation]:
        """Advisory findings in force (S16): reported, never failing."""
        return [v for v in self.violations if v.advisory and not v.waived]

    @property
    def ok(self) -> bool:
        return not self.unwaived

    def counts(self, waived: bool = False) -> dict[str, int]:
        """Violations by rule id (unwaived only, unless ``waived``)."""
        pool = self.violations if waived else self.unwaived
        return dict(sorted(Counter(v.rule for v in pool).items(), key=lambda kv: _rule_key(kv[0])))

    def sort(self) -> None:
        self.violations.sort(key=lambda v: (v.file, v.line, _rule_key(v.rule), v.message))

    def summary(self) -> str:
        waived = sum(1 for v in self.violations if v.waived)
        by_rule = " ".join(f"{k}={n}" for k, n in self.counts().items())
        if self.profile != "house":  # no golden, walkthrough or waiver rule ran
            text = (f"lint (profile {self.profile}: {' '.join(self.rules)}): {self.modules} "
                    f"modules checked; {len(self.unwaived)} violations")
            return text + (f" ({by_rule})" if by_rule else "")
        text = (
            f"lint: {self.modules} modules checked, {self.golden_found} golden functions found, "
            f"{self.walkthrough_sections} walkthrough sections found, "
            f"{len(self.waivers)} waivers in force; "
            f"{len(self.unwaived)} violations, {waived} waived"
        )
        if self.advisories:
            text += f", {len(self.advisories)} advisory"
        text += f" ({by_rule})" if by_rule else ""
        if self.newer_rules:
            from .versions import summary_clause

            text += summary_clause(self)
        return text

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "root": self.root,
            "profile": self.profile,
            "rules": self.rules,
            "violations": [asdict(v) for v in self.violations],
            "counts": self.counts(),
            "summary": {
                "modules": self.modules,
                "golden_found": self.golden_found,
                "walkthrough_sections": self.walkthrough_sections,
                "waivers": self.waivers,
                "violations": len(self.unwaived),
                "waived": sum(1 for v in self.violations if v.waived),
                "advisory": len(self.advisories),
            },
            "notes": self.notes,
            "tools": self.tools,
            "gaps": self.gaps,
            "headers": self.headers,
            "newer_rules": self.newer_rules,
            "reference": self.reference,
        }


def _rule_key(rule: str) -> tuple[str, int]:
    head, digits = rule[:1], rule[1:]
    return (head, int(digits)) if digits.isdigit() else (rule, 0)
