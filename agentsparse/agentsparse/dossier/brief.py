"""The brief: the first page of the dossier (``dossier.md``), about one screen and a half.

In order: the study in four lines, the contract gate, the commit and a health line (shown
only when something is stale, failed or retracted); the **trade-off table**
(:mod:`.tradeoff`); a plot of the main trade-off when there is one (:mod:`.plot`); the
brief's questions, each with one sentence from the records (``plan_answers``) beside the
author's statement; what was not shown, five lines at most. Everything links to the audit
(``audit.md``), where every record the brief cites has its row.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from agentsparse import results

from . import declared, docs, plot, present, tradeoff
from .doc import Details, Doc, Figure
from .evidence import (
    activity_text,
    fmt,
    param_text,
    ran_other_design,
    unit_match_text,
)

if TYPE_CHECKING:
    from .report import Builder

Row = dict[str, Any]

MAX_NOT_SHOWN = 5


def first_sentence(text: str, limit: int = 240, at_least: int = 0) -> str:
    """The first sentence of ``text`` on one line (and the next ones while it is shorter
    than ``at_least``), cut at a word near ``limit``. A table in the text ends it."""
    text = " ".join(text.split())
    table = re.search(r"\s\|\s|\|---", text)
    if table:
        text = text[:table.start()].rstrip(" :") + ("" if text[:table.start()].rstrip()
                                                     .endswith(".") else " (table in the "
                                                     "audit).")
    out, rest = "", text
    while rest and (not out or len(out) < at_least):
        m = re.search(r"(?<=[.!?])\s+(?=[A-Z`(*])", rest)
        piece, rest = (rest[:m.start()], rest[m.end():]) if m else (rest, "")
        out = f"{out} {piece}".strip()
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"
    return out


# The Unit line shows the brief's whole first paragraph up to this many characters.
UNIT_LIMIT = 600
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*(?=\s+[A-Z`(*\"]|\s*$)")


def unquoted_paragraph(body: str | None) -> str:
    """The first paragraph of a brief section on one line, block-quote markers (``> ``)
    removed: a brief that quotes the researcher's words is read as those words."""
    if not body:
        return ""
    return docs.first_paragraph("\n".join(re.sub(r"^\s*>\s?", "", ln)
                                          for ln in body.strip().splitlines()))


def bounded_paragraph(text: str, limit: int = UNIT_LIMIT, where: str = "brief.md") -> str:
    """``text`` on one line, whole when it fits in ``limit`` characters; else cut at the
    last sentence end before ``limit`` (a word, when no sentence ends there) and said:
    ``… (the rest of the paragraph is in brief.md)``."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    ends = [m.end() for m in _SENTENCE_END.finditer(text) if m.end() <= limit]
    cut = text[:ends[-1]] if ends else text[:limit].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{cut.rstrip()} … (the rest of the paragraph is in {where})"


def short_question(q: str, limit: int = 170) -> str:
    """The question itself: the last sentence that asks something, else the first."""
    q = " ".join(q.split())
    if len(q) <= limit:
        return q
    asks = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", q) if s.endswith("?")]
    text = asks[-1] if asks else q
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"
    return text


class BriefBuilder:
    def __init__(self, b: Builder, audit: str = "audit.md", figure: str = "") -> None:
        self.b = b
        self.audit = audit
        self.audit_html = audit[:-3] + ".html" if audit.endswith(".md") else audit
        self.figure = figure
        self.svg: str | None = None
        self.doc = Doc(title=f"Feasibility dossier: {b.st.name}", stamp=b.doc.stamp,
                       short=b.doc.short, rec_href=f"{self.audit_html}#r-",
                       links={audit: self.audit_html})
        # a record link written for the old one-page dossier (dossier.html#r-<id>) lands
        # on the audit, where the record list now is
        self.doc.script = ("(function(){var h=location.hash;if(/^#r-/.test(h)&&"
                           "!document.getElementById(h.slice(1)))location.replace("
                           f"'{self.audit_html}'+h);}})();")

    def link(self, anchor: str, text: str) -> str:
        return f"[{text}]({self.audit}#{anchor})"

    # .. the page .........................................................................

    def build(self) -> Doc:
        self.header()
        self.table()
        self.declared_tables()
        self.questions()
        self.not_shown()
        return self.doc

    def header(self) -> None:
        b, d = self.b, self.doc
        st = b.st
        lines = []
        harness = str(st.harness.get("name", "none"))
        for label, name in (("Unit", "unit"), ("Landing spot", "landing spot"),
                            ("Workload", "workload"), ("Baseline", "baseline")):
            body = b.brief.section(name)
            if body is None or docs.is_template(body):
                text = "*not written in brief.md*" if b.brief.exists else "*no brief.md*"
            elif label == "Unit":  # what is built: the paragraph whole (bounded)
                text = bounded_paragraph(unquoted_paragraph(body))
            else:
                text = first_sentence(docs.first_paragraph(body))
            if label == "Landing spot":
                if text and not text.endswith((".", "!", "?", "*")):
                    text += "."
                base = st.harness.get("baseline", "none")
                text += (f" Harness: `{harness}`" + (f", baseline unit `{base}`."
                                                     if base not in ("", "none") else ".")
                         if harness != "none" else " Harness: none (the unit's own "
                         "simulation).")
            lines.append(f"**{label}.** {text}")
        if b.boundary is not None:  # the contract's boundary facts, one line each
            for label, text in b.boundary.facts():
                text = first_sentence(text)
                lines.append(f"**{label} (contract).** {text[:1].upper()}{text[1:]}")
        d.ul(lines)
        status = "no contract.md"
        if b.contract.exists:
            cs = docs.contract_state(b.contract)
            status = {"approved": "**approved** by the researcher",
                      "approved-by-agent": "**approved by the agent only**: the researcher "
                                           "has not reviewed it",
                      "draft": "**draft**: the human gate before hardware is not passed",
                      "missing": "no `Status:` line",
                      "unclear": "status unclear"}.get(cs.state, cs.state)
        commit = f"commit `{b.head}`" if b.head else "not a git repository"
        tour = ""
        if (b.root / "tour.toml").is_file():  # the design browser opens on its tour
            tour = " · [guided tour of the design](design.html#tour)" + (
                "" if (b.root / "design.html").is_file() else " (write it: `asp doc` first)")
        d.p(f"Contract {status} · {commit} · "
            f"{len(b.rows) + len(getattr(b, 'control_rows', []))} records · "
            f"{self.link('verdict', 'full audit')}{tour}", "small")
        pins = getattr(b, "pins", [])
        if pins:  # what the golden was checked against: files of another study, pinned
            d.p("**Pinned from other studies** (`[[depends]]`): " + "; ".join(pins) + ".",
                "small")
        kernel_units = getattr(b, "kernel_units", [])
        if kernel_units:  # a kernel study's units, each at its study's pin (2026-11-27)
            d.p("**Units of other studies** (`[[kernel.unit]]`): " + "; ".join(kernel_units)
                + ".", "small")
        health = []
        stale = len(b.stale_ids)
        if stale:
            in_table = len(b.stale_ids & set(b.tradeoff.ids() if b.tradeoff else []))
            from . import staleness

            checker = sum(1 for c in b.stale_causes.values() if c == staleness.CAUSE_CHECKER)
            health.append(f"{stale} record(s) in the audit may be stale"
                          + (f" ({in_table} in the table, marked †)" if in_table else
                             " (none in the table)")
                          + (f"; {checker} of them only because a property or checker file "
                             "changed (checker changed, not the design)" if checker else ""))
        if b.dirty_ids:
            in_table = len(b.dirty_ids & set(b.tradeoff.ids() if b.tradeoff else []))
            health.append(f"{len(b.dirty_ids)} from a modified working tree"
                          + (f" ({in_table} in the table, marked °)" if in_table else ""))
        if b.unknown_ids:
            health.append(f"{len(b.unknown_ids)} whose commit cannot be checked")
        if b.dirty_unknown_ids:
            health.append(f"{len(b.dirty_unknown_ids)} whose dirtiness is unknown")
        if b.off_pin_ids:
            health.append(f"{len(b.off_pin_ids)} made off the framework pin")
        if b.no_identity:
            health.append(f"{len(b.no_identity)} card records carry no bitstream identity "
                          "(made before the identity cutoff)")
        if b.unverified:
            health.append(f"{len(b.unverified)} card run(s) with an UNVERIFIED identity, "
                          "left out of every table and answer")
        if b.unit_rechecked:
            health.append(f"{len(b.unit_rechecked)} engine run(s) imported as this design "
                          "ran an earlier revision (a file of it changed since, or its "
                          "commit is not in the history)")
        # every failed run counts: one the author cites is a negative result, still failed
        for v in getattr(b, "controls", []):  # declared negative controls
            health.append(v.line() + (" (PROBLEM)" if v.problem else ""))
        failed = len(b.failed_runs()) + len(b.negative)
        if failed:
            health.append(f"{failed} failed run(s)"
                          + (f" ({len(b.negative)} cited by the author as negative results)"
                             if b.negative else ""))
        no_verdict, unwitnessed = (len(b.unproven[k]) for k in ("unknown", "vacuity_unchecked"))
        if no_verdict or unwitnessed:  # formal records that are not proofs
            health.append(", ".join(x for x in (
                f"{no_verdict} proof(s) without a verdict" if no_verdict else "",
                f"{unwitnessed} vacuity unchecked" if unwitnessed else "") if x)
                + " (formal: NOT PROVEN)")
        if b.retracted:
            health.append(f"{len(b.retracted)} retracted")
        if b.superseded and not b.include_superseded:
            # failed as read: a run stamped ok that missed timing is a failed run too
            from agentsparse.results.query import passed

            old_failed = sum(1 for r in b.superseded_rows if not passed(r))
            health.append(f"{len(b.superseded)} superseded by a later revision, left out"
                          + (f" ({old_failed} of them failed runs)" if old_failed else ""))
        if health:
            d.p("**Health:** " + ", ".join(health) + " · "
                + self.link("health", "record health"), "small")
        if b.foreign:  # asp xclbin run in this study: not its design, their own table
            bad = sum(1 for r in b.foreign if not r.get("ok"))
            unver = sum(1 for r in b.foreign
                        if (r.get("tools") or {}).get("identity_unverified"))
            d.p(f"**Card runs of other designs:** {len(b.foreign)} record(s) of "
                f"`asp xclbin run` (`harness = foreign`)"
                + (f", {bad} failed" if bad else "")
                + (f", {unver} with an UNVERIFIED identity" if unver else "")
                + "; not evidence for this study's design · "
                + self.link("foreign", "what ran"), "small")
        progs = getattr(b, "programs", [])
        if progs:  # asp seq record: the call path, their own table
            bad = sum(1 for r in progs if not r.get("ok"))
            d.p(f"**Sequencer program runs:** {len(progs)} record(s) of `asp seq record`"
                + (f", {bad} failed" if bad else "")
                + "; the call path, not a design point · "
                + self.link("programs", "the runs"), "small")
        if stale:
            d.p(self._stale_split(), "small")

    def _stale_split(self) -> str:
        """What *stale* means, in one clause, and the count split by cause: a change to a
        source file of the design, to the parameters or settings, to a cited record; and
        the older records nothing of which changed (not counted as stale)."""
        from . import staleness

        causes = list(self.b.stale_causes.values())
        words = ((staleness.CAUSE_SOURCE, "a source file of their design"),
                 (staleness.CAUSE_SETTINGS, "their parameters or settings"),
                 (staleness.CAUSE_LAW, "the linear law their data was quantized by (old "
                                       "law)"),
                 (staleness.CAUSE_RECORD, "a record they cite"),
                 (staleness.CAUSE_CHECKER, "only a package property or checker file they "
                                           "bound (checker changed: their design did not)"))
        parts = [f"{causes.count(k)} after a change to {w}" for k, w in words
                 if causes.count(k)]
        text = ("**May be stale**: something the record consumed changed after the commit it "
                "was recorded at; here " + ", ".join(parts))
        if self.b.older_fresh:
            text += (f". The other {self.b.older_fresh} record(s) from earlier commits are "
                     "not counted: nothing they consumed changed")
        return text + "."

    def declared_tables(self) -> None:
        """The tables study.toml declares (``[[dossier.tables]]``, :mod:`.declared`)."""
        for k, spec in enumerate(self.b.declared.tables):
            t = declared.build_table(spec, self.b.ok)
            self.b.shown.update(i for row in t.rows for i in row.ids)
            declared.render(self.doc, t, f"declared-{k + 1}",
                            more=" in the " + self.link(f"declared-{k + 1}", "audit"),
                            marks={"stale": self.b.stale_ids, "dirty": self.b.dirty_ids})

    # .. the trade-off table ................................................................

    def table(self) -> None:
        b, d = self.b, self.doc
        d.h(2, "Trade-off", "tradeoff")
        t = b.tradeoff
        if t is None or not t.columns:
            d.p("**No headline number yet**: the study has no record of its own unit with a "
                "task, cost, behaviour or projection metric. "
                + self.link("verdict", "What the records hold is in the audit."), "empty")
            self.other_revisions()
            return
        stale = b.stale_ids
        points = self._points_text(t)
        d.p(points + " Each cell is one number, then the candidate against the baseline "
            "(× is candidate ÷ baseline, % the change); the tier is under each heading; "
            "↓ or ↑ says which way is better.", "small")
        header = ["Design point"] + [f"{c.header()} · `{c.tier}`" for c in t.columns]
        rows, titles = [], []
        used: set[str] = set()
        for i, row in enumerate(t.rows):
            cells, tips = [row.label], [""]
            for j, col in enumerate(t.columns):
                c = t.cell(i, j)
                if not c.ids:
                    cells.append(f"*{present.NOT_MEASURED}*")
                    tips.append("")
                    continue
                text = c.text
                if c.band:
                    text += f" {{dim:{c.band}}}"
                elif c.ratio:
                    text += f" {{dim:{c.ratio}}}"
                marks = list(c.marks)
                if "dirty" not in marks and any(x in b.dirty_ids for x in c.ids):
                    marks.append("dirty")
                if "stale" not in marks and any(x in stale for x in c.ids):
                    marks.append("stale")
                used.update(marks)
                text += "".join(f"{{mark:{m}}}" for m in marks)
                cells.append(text)
                who = ["this record"] + (["its baseline"] if len(c.ids) > 1 else [])
                tips.append("records: " + ", ".join(
                    f"{b.doc.short.get(x, x)} ({w})" for x, w in zip(c.ids, who, strict=False))
                    + f" · tier {col.tier}")
            rows.append(cells)
            titles.append(tips)
        tab = d.table(header, rows)
        tab.kind = "tradeoff"
        tab.titles = titles
        tab.numeric = list(range(1, len(header)))
        tab.row_ids = [".base"] + [""] * (len(rows) - 1)
        notes = []
        if t.folded:
            notes.append("Same at every point: " + "; ".join(t.folded) + ".")
        choices: dict[str, list[str]] = {}  # the same choice in several columns: one line
        for col in t.columns:
            parts = []
            for dim, val in col.chosen.items():
                other = col.others.get(dim, [])
                parts.append(_dim_text(dim, val) + (
                    f" (also recorded: {', '.join(_dim_text(dim, o) for o in other)})"
                    if other else ""))
            if parts:
                choices.setdefault("; ".join(parts), []).append(_short_col(col.header()))
        for text, cols in choices.items():
            notes.append(f"{', '.join(cols)}: {text}.")
        tier_notes: dict[str, list[str]] = {}  # one line per fallback: columns grouped
        for col in t.columns:
            if col.tier_note:
                tier_notes.setdefault(col.tier_note, []).append(_short_col(col.header()))
        for text, cols in tier_notes.items():
            notes.append(f"{', '.join(cols)}: {text}.")
        unlike = [f"{t.rows[i].label}, {_short_col(t.columns[j].header())}: "
                  + ", ".join(c.unlike) for (i, j), c in sorted(t.cells.items()) if c.unlike]
        if unlike:
            notes.append("Ratios over a baseline recorded differently (≠): "
                         + "; ".join(unlike) + ".")
        if t.port_timing:
            notes.append("Synthesis cells, ports: " + "; ".join(
                f"{how} ({', '.join(_short_col(c) for c in cols)})"
                for how, cols in t.port_timing.items()) + ".")
        if t.ports_otherwise:
            mark = present.MARKERS["ports"][0]
            cells = "; ".join(f"{t.rows[i].label}, {_short_col(t.columns[j].header())}: {how}"
                              for (i, j), how in sorted(t.ports_otherwise.items()))
            if t.ports_declared == "untimed":  # the study declares no io_delay_ns
                notes.append(f"Ports timed with stated delays while the study declares none "
                             f"(study.toml [target] io_delay_ns) ({mark}): {cells}. Quote "
                             "these as timed with those delays (asp synth --io-delay), not "
                             "as an untimed run.")
            else:
                notes.append(f"Ports timed otherwise than the study declares "
                             f"({t.ports_declared}; study.toml [target] io_delay_ns) ({mark}): "
                             f"{cells}. Re-run the synthesis with the declared timing (asp "
                             "synth) before quoting these.")
        if t.mixed:
            notes.append("One row is not one measurement: its columns were measured at "
                         "different points (" + "; ".join(t.mixed) + ").")
        notes += self._power_notes(t)
        if t.plan_unused:
            notes.append("Not rows: the evidence plan names " + "; ".join(
                f"{k} = {', '.join(fmt(v) for v in vs)}" for k, vs in t.plan_unused.items())
                + ", which no record carrying its question's metrics states (records "
                "without those metrics do); name the parameters the question's records "
                "carry to choose the rows.")
        if used:
            notes.append("Marks: " + "; ".join(f"{present.MARKERS[m][0]} "
                                               f"{present.MARKERS[m][1]}"
                                               for m in present.MARKERS if m in used) + ".")
        rest = list(t.left_out)
        if t.dropped:
            rest.append("columns " + ", ".join(_short_col(x) for x in
                                               dict.fromkeys(t.dropped)))
        if rest:
            notes.append("Not in this table: " + "; ".join(rest) + " "
                         f"({self.link('verdict', 'audit')}).")
        for n in notes:
            d.p(n, "small")
        scope_items = self._scope_summary(t)
        if scope_items:
            line = " · ".join(s.rstrip(".") for s in scope_items if s)
            d.p(f"**Scope & verification:** {line}.", "small")
        self.other_revisions()
        contract_lines = self._boundary_lines(t)
        if contract_lines:  # the contract's expectation and state questions, own line
            d.p("**Against the contract:** " + " · ".join(s.rstrip(".") for s in
                                                          contract_lines) + ".", "small")
        self.sources(t)
        self.figure_block(t)

    def _power_notes(self, t: tradeoff.TradeOff) -> list[str]:
        """A power column is a rate, not an energy: said under the table, with the time
        per element or vector the table shows beside it (and the rows where that time was
        not measured), or that it shows none; energy only as a record states it."""
        power = [c for c in t.columns if c.metric in results.conventions.POWER_METRICS]
        if not power:
            return []
        timed = [j for j, c in enumerate(t.columns) if c.metric in present.CYCLE_FAMILY]
        heads = ", ".join(_short_col(c.header()) for c in power)
        energy = sorted({m for r in self.b.ok for m in r.get("metrics", {})
                         if m.startswith("energy")})
        if energy:
            tail = ("; energy itself is recorded as " + ", ".join(f"`{m}`" for m in energy)
                    + f" ({self.link('verdict', 'audit')})")
        else:
            tail = "; no record states energy"
        if not timed:
            return [f"{heads} alone is not energy: energy per vector also needs the time "
                    f"per vector, which this table does not show{tail}."]
        j = timed[0]
        pj = [k for k, c in enumerate(t.columns) if c in power]
        missing = [t.rows[i].label for i in range(1, len(t.rows))
                   if any(t.cell(i, k).ids for k in pj) and not t.cell(i, j).ids]
        col = t.columns[j]
        cycles = "" if col.metric == "time_us" else ", in cycles: divide by the clock"
        return [f"{heads} alone is not energy: energy is power × time, and the time per "
                f"element or vector is the {_short_col(col.header())} column (`{col.tier}`"
                f"{cycles})"
                + (f", not measured at {', '.join(missing)}" if missing else "")
                + f"{tail}."]

    def _scope_summary(self, t: tradeoff.TradeOff) -> list[str]:
        """Verification coverage and power provenance, summarised under Page 1's trade-off
        table, when the records hold such facts."""
        b = self.b
        out: list[str] = []

        # Every-frame words_checked vs sampled frames_checked on fpga / sim_rtl runs
        cov_all = [
            r for r in b.ok
            if r.get("role") == "candidate" and r.get("tier") in ("fpga", "sim_rtl")
            and (results.value(r, "words_checked") is not None
                 or results.value(r, "frames_checked") is not None)
        ]
        # an engine run of a unit that is not this study's design checks nothing about it
        # (bridge.engine_run.study_match): never the scope line's check; the brief names
        # them per bitstream below the table (_other_revisions)
        # (a card run whose identity is unverified is not in b.ok at all)
        cov_recs = [r for r in cov_all if not ran_other_design(r)]
        if cov_recs:
            from agentsparse.project.tiers import rank, when

            best = max(cov_recs, key=lambda r: (rank(r["tier"]),
                                                results.value(r, "words_checked") is not None,
                                                when(r)))
            wc = results.value(best, "words_checked")
            fc = results.value(best, "frames_checked")
            mism = results.value(best, "mismatches")
            ref = "{rec:" + best["id"] + "}"
            if isinstance(wc, int | float) and not isinstance(wc, bool):
                msg = f"`{best['tier']}` check ({ref}): {int(wc):,} words checked"
                if isinstance(fc, int | float) and not isinstance(fc, bool):
                    msg += f" across {int(fc):,} frames"
                if isinstance(mism, int | float) and not isinstance(mism, bool):
                    msg += f", {int(mism)} mismatches"
                out.append(msg)
            elif isinstance(fc, int | float) and not isinstance(fc, bool):
                tot = results.value(best, "frames") or results.value(best, "elems")
                sampled = (isinstance(tot, int | float) and not isinstance(tot, bool)
                           and fc < tot)
                msg = (f"`{best['tier']}` check ({ref}): {int(fc):,} frames "
                       + (f"sampled of {int(tot):,}" if sampled else "checked"))
                if isinstance(mism, int | float) and not isinstance(mism, bool):
                    msg += f", {int(mism)} mismatches"
                out.append(msg)
            if (best.get("tools") or {}).get("engine_run"):
                out.append(engine_identity_text(best))
        elif cov_all:  # every check there is ran another revision: said, not left blank
            out.append(f"no `fpga` or `sim_rtl` check of the current design: the "
                       f"{len(cov_all)} checking run(s) recorded ran another revision of the "
                       "unit (listed below the table)")

        # Activity source on Page-1 power columns
        for j, col in enumerate(t.columns):
            if col.metric not in results.conventions.POWER_METRICS:
                continue
            p_recs = [b.by_id[t.cell(i, j).ids[0]] for i in range(1, len(t.rows))
                      if t.cell(i, j).ids and t.cell(i, j).ids[0] in b.by_id]
            acts = list(dict.fromkeys(activity_text(r) for r in p_recs))
            if acts:
                out.append(f"{_short_col(col.header())} activity: {'; '.join(acts)}")
        return out

    def other_revisions(self) -> None:
        """The engine runs of other revisions of the unit, per bitstream (below the
        trade-off table, or in its place when the study has no headline number)."""
        earlier = self._other_revisions()
        if earlier:
            untold = any(str((r.get("tools") or {}).get("unit_matches_study", ""))
                         .startswith("unknown") for r in self.b.ok)
            self.doc.p("**Engine runs of other revisions of the unit** (each bitstream was "
                       "built from a revision whose files differ from this study's design"
                       + (", or from one that cannot be told" if untold else "")
                       + "; not a check or a cell of it):", "small")
            self.doc.ul(earlier)

    def _earlier(self, commit: str) -> bool:
        """``commit`` is an ancestor of the study's HEAD (``git merge-base``)."""
        from agentsparse.hwtools import launch

        p = launch.git(["-C", str(self.b.root), "merge-base", "--is-ancestor", str(commit),
                        "HEAD"], timeout=30)
        return bool(p.ran and p.returncode == 0)

    def _other_revisions(self) -> list[str]:
        """One line per bitstream for the engine runs of another revision of the unit
        (``unit_matches_study = false``): what ran (the build, its kernel clock, the unit
        study's commit and tag, the first file that differs from this study), the model
        runs' frame check, and the sparse run against the dense mode on the same frames,
        each cited. Kept out of the trade-off table and the scope line."""
        from agentsparse.project.tiers import when

        recs = [r for r in self.b.ok if ran_other_design(r)
                and (r.get("tools") or {}).get("engine_run")]
        by: dict[str, list[Row]] = {}
        for r in sorted(recs, key=when):
            t = r.get("tools") or {}
            name = str(t.get("bitstream_build") or t.get("bitstream") or
                       f"{t.get('backend', '?')} backend")
            by.setdefault(name, []).append(r)

        def ref(r: Row) -> str:
            return "{rec:" + r["id"] + "}"

        def num(v: Any) -> str:
            return f"{round(v):,}" if isinstance(v, int | float) else "?"

        def data(w: str) -> str:  # model:dataset:options -> dataset
            parts = str(w or "").split(":")
            return parts[1] if len(parts) > 1 else str(w or "?")

        lines = []
        # the latest link first (the bitstream a reader looks for)
        for name, rs in sorted(by.items(), key=lambda kv: (
                str((kv[1][-1].get("tools") or {}).get("bitstream_linked", "")),
                when(kv[1][-1])), reverse=True):
            t = rs[-1].get("tools") or {}
            clk = t.get("clk_mhz")
            req = t.get("requested_mhz")
            what = f"kernel clock {clk} MHz" + (f" of {req} requested"
                                                if req and clk and req != clk else "")
            unit = t.get("unit_study_commit")
            what += (f"; unit at `{unit}`" + (f", tag `{t['unit_study_tag']}`"
                                              if t.get("unit_study_tag") else "")
                     + (", an earlier commit of this study" if self._earlier(unit) else "")
                     if unit else "")
            diff = unit_match_text(rs[-1])
            if diff:
                what += f"; {diff}"
            if t.get("identity_read") == "import":
                what += "; identity read at import"
            if t.get("identity_unverified"):
                what += f"; IDENTITY UNVERIFIED: {t['identity_unverified']}"
            parts = [f"bitstream `{name}` ({what})"]
            runs = [r for r in rs if r.get("link") == "function" and r["role"] == "candidate"]
            if runs:
                frames = sum(results.value(r, "frames_checked") or 0 for r in runs)
                mism = sum(results.value(r, "mismatches") or 0 for r in runs)
                sets = ", ".join(dict.fromkeys(data(r.get("workload")) for r in runs))
                parts.append(f"{len(runs)} model run(s) ({sets}): {num(frames)} frames "
                             f"compared with the policy, {num(mism)} mismatches ("
                             + " ".join(ref(r) for r in runs) + ")")
            bases = {r.get("workload"): r for r in rs
                     if r.get("link") == "behaviour" and r["role"] == "baseline"}
            pairs = [(r, bases[r.get("workload")]) for r in rs
                     if r.get("link") == "behaviour" and r["role"] == "candidate"
                     and r.get("workload") in bases]
            if pairs:
                layers = str(pairs[0][0].get("workload", "")).rpartition("layers=")[2]
                bits = []
                for m, label in (("cycles_per_frame", "cycles"),
                                 ("bytes_read_per_frame", "bytes read")):
                    got = [(results.value(c, m), results.value(b, m)) for c, b in pairs]
                    got = [(c, b) for c, b in got if isinstance(c, int | float)
                           and isinstance(b, int | float) and b]
                    if not got:
                        continue
                    if len(got) == 1:
                        c, b = got[0]
                        bits.append(f"{num(c)} against {num(b)} {label} per frame "
                                    f"(×{c / b:.3g})")
                    else:
                        rat = sorted(c / b for c, b in got)
                        bits.append(f"{label} per frame ×{rat[0]:.3g} to ×{rat[-1]:.3g}")
                if bits:
                    parts.append(f"the sparse run against the dense mode on the frames of "
                                 f"layer(s) {layers or '?'}: " + ", ".join(bits) + " ("
                                 + "; ".join(f"{ref(c)} ÷ {ref(b)}" for c, b in pairs) + ")")
            lines.append("; ".join(parts) + ".")
        return lines

    def _boundary_lines(self, t: tradeoff.TradeOff) -> list[str]:
        """From the contract's "Boundary and state": one line of state questions about
        records the table shows, and each expectation beside the ratios of its column."""
        b = self.b
        out: list[str] = []
        if b.boundary is None:
            return out
        shown = set(t.ids())
        asks = [pt.question for pt in (b.state_check.questions if b.state_check else [])
                if pt.rec["id"] in shown]
        if asks:
            out.append("state question: " + " ".join(asks[:2])
                       + (f" (and {len(asks) - 2} more in the audit)" if len(asks) > 2
                          else ""))
        for exp in b.boundary.expectations:
            if exp.factor is None or not exp.metric:
                continue
            for j, col in enumerate(t.columns):
                if col.metric != exp.metric:
                    continue
                got = [f"{t.cell(i, j).ratio} at {t.rows[i].label}"
                       for i in range(1, len(t.rows)) if t.cell(i, j).ratio
                       and self._at(t.cell(i, j).ids, exp.where)]
                if got:
                    because = f", because {exp.because}" if exp.because else ""
                    out.append(f"expected (contract): about {fmt(exp.factor)}× the baseline "
                               f"in {_short_col(col.header())}{because}; measured "
                               + ", ".join(got))
                break
        return out

    def _at(self, ids: list[str], where: dict[str, list[Any]]) -> bool:
        """The cell's record is at one of ``where``'s points (an expectation's ``at NAME =
        V``); every cell when it names none."""
        if not where:
            return True
        rec = self.b.by_id.get(ids[0]) if ids else None
        if rec is None:
            return False
        p = tradeoff.effective_params(rec, self.b.sidecars)
        return all(p.get(k) in vs for k, vs in where.items())

    def _points_text(self, t: tradeoff.TradeOff) -> str:
        if t.points_text:
            return t.points_text
        by_src: dict[str, list[str]] = {}
        for k, v in t.fixed.items():  # which declaration or default each value is
            by_src.setdefault(t.fixed_from.get(k, ""), []).append(f"{k} = {fmt(v)}")
        fixed = "; ".join(", ".join(vs) + (f" ({src})" if src else "")
                          for src, vs in by_src.items())
        if t.row_params:
            what = " × ".join(t.row_params)
            src = {"evidence plan": "the points the contract's evidence plan names",
                   "swept parameter": "the parameter the records sweep (no evidence plan "
                                      "names points)"}.get(t.source, t.source)
            text = f"Rows: the baseline, then {what} at {src}"
        else:
            text = "Rows: the baseline and the study's unit (one design point)"
        text += f", at {fixed}." if fixed else "."
        if t.held_note:
            text += f" Note: {t.held_note}."
        return text

    def sources(self, t: tradeoff.TradeOff) -> None:
        """The records behind every cell, one line per column (Markdown keeps the list;
        HTML shows the ids on hover and collapses it)."""
        items = []
        for j, col in enumerate(t.columns):
            parts: list[tuple[list[str], str]] = []  # (row labels, refs); equal refs merge
            for i, row in enumerate(t.rows):
                c = t.cell(i, j)
                if c.ids:
                    refs = " ÷ ".join("{rec:" + x + "}" for x in c.ids[:2])
                    if parts and parts[-1][1] == refs:
                        parts[-1][0].append(_short_label(row.label))
                    else:
                        parts.append(([_short_label(row.label)], refs))
            items.append(f"{col.header()} (`{col.tier}`): " + "; ".join(
                f"{' / '.join(labels)} {refs}" for labels, refs in parts))
        det = Details("Records behind each cell (value ÷ its baseline)")
        from .doc import Bullets

        det.blocks.append(Bullets(items))
        self.doc.blocks.append(det)

    def figure_block(self, t: tradeoff.TradeOff) -> None:
        pd = tradeoff.plot_data(t)
        if pd is None or not self.figure:
            return
        self.svg = plot.svg(pd)
        xm, ym = present.metric(pd.x_metric), present.metric(pd.y_metric)
        over = " × ".join(t.row_params)
        refs = " ".join("{rec:" + i + "}" for i in pd.ids)
        cap = (f"{ym.label} against {xm.label.lower()}"
               + (" ÷ baseline" if pd.x_ratio else "") + (f" over {over}" if over else "")
               + f"; the baseline is the square. From the table above: {refs}.")
        alt = cap.split(";")[0]
        self.doc.blocks.append(Figure(self.svg, self.figure, cap, alt))

    # .. questions ................................................................................

    def questions(self) -> None:
        b, d = self.b, self.doc
        d.h(2, "Questions", "questions")
        if not b.qrows:
            d.p("The brief states no questions yet.", "empty")
            return
        rows = []
        for row in b.qrows:
            n = row["n"]
            answer = self.answer_sentence(row)  # first: it may qualify the status
            ans = b.plan_answers.get(n)
            hang = [r["id"] for r in (ans.records if ans else [])
                    if r["id"] in getattr(b, "hang_failed", set())]
            if hang and HANG_FAILED not in answer:  # named whatever the sentence summarised
                answer += (f"; **{HANG_FAILED}: " + " ".join("{rec:" + i + "}" for i in hang)
                           + "**")
            status = _status(row)
            if row["state"] == "below" and row.get("planned"):
                # records below the planned tier do not answer the question: a C simulation
                # that is bit exact says nothing of a hang the plan's co-simulation would
                # show (2026-11-29: a deadlock question read "bit exact yes")
                answer = (f"not answered at the planned `{row['planned']}`; only at "
                          f"`{row['tier']}`, which cannot answer it in its place: " + answer)
            if HANG_FAILED in answer and status.endswith(" as planned"):
                # never "as planned" while a planned point's latest stall run failed
                status = status[:-len(" as planned")] + ", failed at a point"
            elif PORT_TIMED in answer and status.endswith(" as planned"):
                status = status[:-len(" as planned")] + ", timing of a port path"
            elif NOT_SUMMARISED in answer and status.endswith(" as planned"):
                # the records exist but the sentence gives no number: status and text agree
                status = status[:-len(" as planned")] + ", not summarised here"
            rows.append([f"Q{n}", short_question(row["q"]), status,
                         answer + " " + self.link(f"q{n}", "→"), self.author(n)])
        tab = d.table(["", "Question", "Status", "From the records", "Author's statement"],
                      rows)
        tab.kind = "questions"

    def author(self, n: int) -> str:
        raw = self.b.written_raw.get(n)
        if raw is None:
            return ""
        src, body, problems = raw
        text = first_sentence(body, 220, at_least=40)
        if problems:
            text += " **(warning: " + problems[0] + ")**"
        return text

    def answer_sentence(self, row: dict[str, Any]) -> str:
        """One sentence from the records that answer the question (``plan_answers``): at
        most two metrics, per value of the parameter the question names (four at most),
        with the baseline and candidate ÷ baseline."""
        b = self.b
        if row["state"] == "unreadable":
            return row["reason"]
        ans = b.plan_answers.get(row["n"])
        if ans is None or ans.chosen is None:
            return row.get("elsewhere") or "no evidence yet"
        # the group a reader compares: candidates beside a baseline, else candidates
        def has(g: Any, role: str) -> bool:
            return any(r["role"] == role for r in g.latest if r in ans.records)

        groups = ([g for g in ans.same if has(g, "candidate") and has(g, "baseline")]
                  or [g for g in ans.same if has(g, "candidate")] or ans.same)
        g = groups[0]
        recs = [r for r in ans.records if r in g.latest]
        cands = [r for r in recs if r["role"] == "candidate"] or recs
        mod_set = set(b.modules)
        top = [r for r in cands if tradeoff.is_top_level(r, str(b.st.top), mod_set)]
        cands = top or cands
        t = b.tradeoff
        is_cost = g.tier in tradeoff.COST_TIERS
        narrowed: list[str] = []
        tier = f"`{g.tier}`"
        if ans.unmatched:  # the plan names points no record sits at: no range over others
            pts = "; ".join(f"{k} = {', '.join(fmt(v) for v in vs)}"
                            for k, vs in ans.unmatched.items())
            names = ", ".join(present.metric(m).label for m in [
                m for m in ans.metrics if any(results.value(r, m) is not None
                                              for r in ans.records)][:2]) or "its metrics"
            others = len({r["id"] for r in ans.records})
            return (f"no record carrying {names} at the plan's points ({pts}); "
                    f"{others} record(s) at other points, not summarised ({tier})")
        # a point whose latest stall run failed is never narrowed away: it answers "no"
        # whatever points the table shows (report.latest_failed_stall)
        hang = getattr(b, "hang_failed", set())
        own = ans.unmatched or ans.where  # the points the question's plan entry names
        if t is not None and set(own) <= set(t.row_params) | set(t.fixed) \
                and not t.plan_unused:
            # the table's points: the same numbers the table shows, not test points (never
            # when the question names points of its own that the table's rows are not, or
            # when the plan's points could not choose the table's rows)
            kept = [r for r in cands
                    if t.admits(tradeoff.effective_params(r, b.sidecars), cost=is_cost)
                    and t.at_clock(r)]
            kept = t.stating(kept, b.sidecars)
            kept += [r for r in cands if r["id"] in hang and r not in kept]
            if kept and len(kept) < len(cands):
                narrowed.append("the table's points")
                cands = kept
        if t is not None and not narrowed and not ans.where:
            # a parameter the table shows one value of (one row, "also recorded" under
            # it): the records at the table's values, the same point the table shows
            # (2026-11-29: after the table stopped making sweep rows of such parameters,
            # the answer read "not summarised" beside a status "as planned")
            picked = {d: v for c in t.columns for d, v in c.chosen.items()
                      if d not in TABLE_DIM_OTHER}
            sub = [r for r in cands
                   if all(tradeoff.dims_of(r, t, b.sidecars).get(d) == v
                          for d, v in picked.items())]
            sub += [r for r in cands if r["id"] in hang and r not in sub]
            if picked and sub and len(sub) < len(cands):
                cands = sub
                narrowed += [_dim_text(d, v) for d, v in picked.items()]
        axis = b._by(cands, row["q"])
        if axis is not None and any(axis in r.get("params", {}) for r in cands):
            # the question names a parameter: the records that state it
            cands = [r for r in cands if axis in r.get("params", {})]
        elif not ans.where and not narrowed:
            indep = _independent(b, cands)
            if len(indep) >= 2:  # unrelated sweeps: one range over them says nothing
                return (f"{len(cands)} record(s) at points the evidence plan does not name "
                        f"(they vary in {', '.join(indep[:4])}"
                        + (" …" if len(indep) > 4 else "") + "), not summarised as one "
                        f"range ({tier}); name the points in the plan")
        bases = [r for r in recs if r["role"] == "baseline"]
        cand_mods = {tradeoff.design_module(r) for r in cands}
        if top:
            unit_bases = [r for r in bases
                          if tradeoff.is_top_level(r, str(b.st.top), mod_set)]
        else:
            unit_bases = [r for r in bases
                          if tradeoff.design_module(r) in cand_mods
                          or tradeoff.design_module(r) not in mod_set]
        if unit_bases or any(tradeoff.design_module(r) in mod_set for r in bases):
            bases = unit_bases
        if t is not None:
            own = frozenset(b.st.baseline_params)
            kept = [r for r in bases
                    if t.admits(tradeoff.effective_params(r, b.sidecars),
                                rows=False, own=own, cost=is_cost)
                    and t.at_clock(r)]
            bases = t.stating(kept, b.sidecars) or bases
        scope = " / ".join(x for x in (g.scope, g.model) if x)
        out = []
        for m in [m for m in ans.metrics if any(results.value(r, m) is not None
                                                for r in cands)][:2]:
            have = cands
            chosen = t.chosen_for(m) if t is not None else {}
            for dim, val in chosen.items():
                sub = [r for r in have if tradeoff.dims_of(r, t, b.sidecars)
                       .get(dim, val) == val]
                if sub and len(sub) < len(have):
                    have = sub
                    narrowed.append(_dim_text(dim, val))
            base_m = [r for r in bases if all(tradeoff.dims_of(r, t, b.sidecars)
                                              .get(d, v) == v for d, v in chosen.items()
                                              if d not in ("projection", "stated inputs"))]
            out.append(self._metric_phrase(g, m, have, base_m or bases, row["q"]))
        if not out:
            return "no candidate value at the plan's points"
        caveat = b.volume_caveat(cands, bases)
        shown = [m for m in ans.metrics if any(results.value(r, m) is not None
                                               for r in cands)][:2]
        if any(m in TIMING_METRICS for m in shown):
            port = next((p for r in [*cands, *bases] if (p := port_limited(r))), None)
            if port:  # never "as planned" from the timing of a handshake (2026-11-29)
                has = any(results.value(r, "datapath_slack_ps") is not None
                          for r in [*cands, *bases])
                out.append(f"**{PORT_TIMED}: the worst path is {port}, not the datapath ("
                           + ("the records' `datapath_slack_ps` times the datapath at this "
                              "clock" if has
                              else "run asp asic again: its records now carry the "
                              "datapath's `datapath_slack_ps`") + ")**")
        text = "; ".join(out + ([f"**{caveat}**"] if caveat else []))
        where = f", {', '.join(dict.fromkeys(narrowed))}" if narrowed else ""
        return (f"{scope}: " if scope and len(ans.same) > 1 else "") + text \
            + f" (`{g.tier}`{where})"

    def _metric_phrase(self, g: Any, m: str, cands: list[Row], bases: list[Row],
                       question: str) -> str:
        info = present.metric(m)
        have = [r for r in cands if results.value(r, m) is not None]
        unit = f" {info.unit}" if info.unit and info.unit != "×" else ""
        vals = [results.value(r, m) for r in have]
        if all(isinstance(v, bool) for v in vals):
            k = sum(1 for v in vals if v)
            text = f"{info.label} yes at {k} of {len(vals)} point(s)"
            # the points that say no are named (any yes/no metric); a stall check whose
            # latest run at the point failed answers for it (report.latest_failed_stall)
            no = [r for r in have if not results.value(r, m)]
            if no:
                hang = [r for r in no if r["id"] in getattr(self.b, "hang_failed", set())]
                text += (f"; no at {len(no)}: " + " ".join("{rec:" + r["id"] + "}"
                                                           for r in no[:4])
                         + (" …" if len(no) > 4 else ""))
                if hang:
                    text = f"**{text} ({HANG_FAILED})**"
            return text
        by = self.b._by(have, question)

        def span(rs: list[Row]) -> str:
            nums = sorted({results.value(r, m) for r in rs
                           if isinstance(results.value(r, m), int | float)})
            if not nums:
                return ""
            lo, hi = present.value_text(m, nums[0]), present.value_text(m, nums[-1])
            return lo if lo == hi else f"{lo}–{hi}"

        if by and any(by in r.get("params", {}) for r in have):
            have = [r for r in have if by in r.get("params", {})]  # never "by = :"
        keys = sorted({fmt(r["params"].get(by)): r["params"].get(by) for r in have}.values(),
                      key=lambda v: (not isinstance(v, int | float), v if isinstance(
                          v, int | float) else str(v))) if by else []
        from agentsparse.results.query import PORT_TIMED_TIERS, port_delays, timing_text

        timings = ({timing_text(port_delays(r)) for r in have}
                   if g.tier in PORT_TIMED_TIERS else set())
        if by and 1 < len(keys) <= 4:
            body = ", ".join(
                f"{by} = {param_text(k)}: "
                f"{span([r for r in have if r['params'].get(by) == k])}"
                for k in keys)
        elif len(timings) > 1:  # a timed and an untimed run: two numbers, never one range
            body = ", ".join(
                f"{span([r for r in have if timing_text(port_delays(r)) == how])}{unit} "
                f"(ports {how})" for how in sorted(timings))
            unit = ""
        else:
            body = span(have) + unit + (f" over {len(have)} points" if len(have) > 1
                                        else "")
            unit = ""
        text = f"{info.label} {body}{unit}"
        if len(timings) == 1 and timings != {"untimed"}:
            text += f" (ports {next(iter(timings))})"
        # a range over records of which some no longer describe the design (an earlier
        # revision of the same point, kept apart by a parameter added since) says so
        old = sum(1 for r in have if r["id"] in self.b.stale_ids)
        if old:
            text += (" (may be stale)" if len(have) == 1 else
                     f" ({old} of the {len(have)} may be stale)")
        base = [r for r in bases if results.value(r, m) is not None]
        keep_v, other_v = tradeoff.one_variant(
            base, str((self.b.st.baseline or {}).get("variant") or ""))
        if other_v:  # one variant, the others named: never a range over two of them
            base = [r for r in base if str(r.get("variant") or "") == keep_v]
        if base:
            text += f" against {span(base)}{f' {info.unit}' if unit or info.unit else ''}" \
                " for the baseline" + (
                    f" ({keep_v or 'no variant'}; also recorded: "
                    + ", ".join(v or "no variant" for v in other_v) + ")" if other_v else "")
        ids = {r["id"] for r in have}
        ratios = [present.ratio_value(m, p["candidate"], p["baseline"])
                  for p in self.b._pairs(g.all_ok, m, g.tier)
                  if p["candidate_id"] in ids and p["baseline_id"]
                  and (not other_v or str(p.get("baseline_variant") or "") == keep_v)]
        ratios = [x for x in ratios if x is not None]
        if ratios:  # formatted as the table formats them
            lo, hi = (present.format_ratio(m, x) for x in (min(ratios), max(ratios)))
            text += f" ({lo})" if lo == hi else f" ({lo} to {hi})"
        dsp = next((d for c in have for b in base
                    if (d := results.query.dsp_differs(c, b, m))), "")
        if dsp:  # a fabric count beside a baseline that holds its product in a DSP
            text += f" (**{dsp}**)"
        return text

    # .. what was not shown ................................................................

    def not_shown(self) -> None:
        b, d = self.b, self.doc
        items: list[str] = []
        below = [f"Q{r['n']} (`{r['tier']}`, plan `{r['planned']}`)" for r in b.qrows
                 if r["state"] == "below"]
        if below:
            items.append("Answered only below the planned tier: " + ", ".join(below) + ".")
        none = [f"Q{r['n']}" for r in b.qrows if r["state"] in ("none", "unplaced")]
        if none:
            items.append("No evidence yet: " + ", ".join(none) + ".")
        unread = [f"Q{r['n']}" for r in b.qrows if r["state"] == "unreadable"]
        if unread:
            items.append("Evidence plan entry unreadable (not matched to records): "
                         + ", ".join(unread) + ".")
        if b.empty_links:
            items.append("No records at all for: " + ", ".join(b.empty_links) + ".")
        asic = str(b.st.target.get("asic", "none"))
        if asic != "none" and not any(r["tier"] in ("synth_asic", "route_asic")
                                      for r in b.ok):
            items.append(f"ASIC cost (`{asic}`) not run.")
        t = b.tradeoff
        if t is not None:
            est = [c.header() for j, c in enumerate(t.columns)
                   if all("estimated" in t.cell(i, j).marks for i in range(len(t.rows))
                          if t.cell(i, j).ids)
                   and any(t.cell(i, j).ids for i in range(len(t.rows)))]
            if est:
                items.append("Estimated, not measured: " + ", ".join(est) + ".")
            prov = [c.header() for j, c in enumerate(t.columns)
                    if any("provisional" in t.cell(i, j).marks for i in range(len(t.rows)))]
            if prov:
                items.append("Priced at a provisional landing spot: " + ", ".join(prov)
                             + " (quote the band).")
        prov_a, _ = docs.assumptions(b.contract) if b.contract.exists else ([], [])
        if prov_a:
            items.append(f"{len(prov_a)} contract assumption(s) still marked provisional "
                         f"({self.link('assumptions', 'audit')}).")
        d.h(2, "What was not shown", "not-shown")
        if not items:
            d.p("Nothing the dossier knows of. " + self.link("not-done", "Audit, section 9")
                + ".", "small")
            return
        extra = len(items) - MAX_NOT_SHOWN
        if extra > 0:
            items = items[:MAX_NOT_SHOWN - 1]
        n_more = len(dict.fromkeys(b.not_done))
        items.append(f"Everything not done ({n_more} item(s)): "
                     + self.link("not-done", "audit, section 9") + "."
                     if extra > 0 or n_more > len(items) else "")
        d.ul([i for i in items if i])


def _independent(b: Builder, rows: list[Row]) -> list[str]:
    """The parameters ``rows`` vary in independently of each other (a width derived from
    another is not one), replicates and run context left out: two or more mean the rows
    pool unrelated sweeps."""
    from .report import _determined, _distinct

    vary = [k for k in b._varying(rows) if k not in tradeoff.REPLICATE_PARAMS
            and k not in tradeoff.CONTEXT_PARAMS and not tradeoff.is_tb_param(k)]
    out: list[str] = []
    for k in sorted(vary, key=lambda k: (-_distinct(rows, k), k)):
        if not any(_determined(rows, a, k) for a in out):
            out.append(k)
    return out


# a table column's chosen dimensions that are not a design parameter
HANG_FAILED = "a stall check failed at its latest run"
TABLE_DIM_OTHER = ("projection", "stated inputs", "baseline variant", "workload")
NOT_SUMMARISED = "not summarised"
TIMING_METRICS = ("fmax_mhz", "wns_ps", "tns_ps", "wns_ns")
PORT_TIMED = "timing of a port path"
_GROUP = re.compile(r"\b(reg2reg|in2reg|reg2out|in2out) (-?[\d.]+) ps (\S+) -> (\S+)")


def port_limited(rec: Row) -> str | None:
    """``"in2out out_ready -> in_ready"`` when a synthesis record's worst path runs to an
    output port (``worst_is_datapath`` false; a record made before that metric: the
    worst of the groups its note lists), else None."""
    if rec.get("tier") not in ("synth_asic", "route_asic"):
        return None
    flag = (rec.get("metrics") or {}).get("worst_is_datapath")
    groups = {g: (float(s), a, e) for g, s, a, e in _GROUP.findall(str(rec.get("note") or ""))}
    if flag is not None and flag.get("value") is not False:
        return None
    if not groups:
        return "a path to an output port" if flag is not None else None
    g = min(groups, key=lambda k: groups[k][0])
    if g in ("in2reg", "reg2reg"):
        return None
    return f"{g} {groups[g][1]} -> {groups[g][2]}"


def _status(row: dict[str, Any]) -> str:
    tier, planned = row["tier"], row["planned"]
    state = row["state"]
    if state == "unplaced":
        return "cannot place"
    if state == "unreadable":
        return "plan entry unreadable"
    if state == "none":
        return "no evidence yet"
    est = " (estimated)" if row["estimated"] else ""
    if state == "answered":
        return f"answered at `{tier}`{est}" + (" as planned" if planned else "")
    if state == "above":
        return f"answered at `{tier}`{est}, above the plan (`{planned}`)"
    return f"partly: only `{tier}`{est} (plan `{planned}`)"


def _dim_text(dim: str, val: str) -> str:
    if dim == "workload":
        return f"workload `{val}`" if val else "no named workload (the testbench's vectors)"
    if dim == "stated inputs":
        return f"stated inputs \"{val}\""
    return f"{dim} = {val}"


def _short_col(text: str) -> str:
    return text.replace(" ↓", "").replace(" ↑", "")


def _short_label(label: str) -> str:
    return label.replace("Baseline: ", "baseline ").replace(" = ", "=")


def card_ran_text(t: dict) -> str:
    """What ran on the card, from a record's ``tools`` (the identity every card-run record
    carries, ``results.card_identity``; contract bridge.md, "What ran on the card"): the
    bitstream (its build directory, else its file name) with its sha256 and UUID, the
    kernel clock achieved (and requested when it differs), the card interface the load was
    checked against, whether the card held that xclbin at run time (``card_xclbin_check``),
    and an unverified identity in capitals."""
    name = t.get("bitstream_build") or (str(t["bitstream"]).rsplit("/", 1)[-1]
                                        if t.get("bitstream") else "")
    ids = [f"sha256 {t['xclbin_sha256'][:12]}" if t.get("xclbin_sha256") else "no sha256"]
    if t.get("xclbin_uuid"):
        ids.append(f"UUID {str(t['xclbin_uuid'])[:8]}")
    parts = [f"bitstream {name or '?'} ({', '.join(ids)})"]
    if t.get("clk_mhz"):
        req = t.get("requested_mhz")
        parts.append(f"kernel clock {t['clk_mhz']} MHz"
                     + (f" ({req} requested)" if req and req != t["clk_mhz"] else ""))
    if t.get("interface_uuid"):
        parts.append(f"interface {str(t['interface_uuid'])[:8]}"
                     + (f" of shell {t['card_shell']}" if t.get("card_shell") else ""))
    if t.get("card_xclbin_check") == "match":
        parts.append("the card held it at run time")
    elif str(t.get("card_xclbin_check", "")).startswith("not made"):
        parts.append(f"loaded bitstream {t['card_xclbin_check']}")
    if t.get("identity_unverified"):
        parts.append(f"IDENTITY UNVERIFIED: {t['identity_unverified']}")
    return ", ".join(parts)


def engine_identity_text(rec: dict) -> str:
    """What an engine run's record ran on, for the dossier (bridge.md, "Engine runs"): on
    the card what ran (:func:`card_ran_text`), the unit study's commit, when the identity
    was read, whether this study holds the unit that ran, and an unverified identity in
    capitals."""
    t = rec.get("tools") or {}
    parts = []
    if t.get("bitstream_build") or t.get("bitstream"):
        parts.append(card_ran_text({k: v for k, v in t.items()
                                    if k != "identity_unverified"}))
    else:
        parts.append(f"{t.get('backend', '?')} backend")
    if t.get("unit_study_commit"):
        parts.append(f"unit study {t['unit_study_commit']}"
                     + (" (dirty)" if t.get("unit_study_dirty") == "true" else ""))
    parts.append(f"identity read at {'the run' if t.get('identity_read') == 'run' else 'import'}")
    if t.get("unit_matches_study"):
        parts.append(f"matches this study: {t['unit_matches_study']}")
    if t.get("identity_unverified"):
        parts.append(f"IDENTITY UNVERIFIED: {t['identity_unverified']}")
    return "ran on " + ", ".join(parts)
