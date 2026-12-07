"""Reading the study documents: brief.md, contract.md, walkthrough.md, decisions.md.

The documents are written by people and agents, so parsing is forgiving: sections are
found by their ``##`` headings (numbering and case ignored), questions are the numbered or
bulleted items of the brief's Questions section, and a section still holding the
template's guidance text counts as not written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# First words of the guidance text the study template puts in each section; a section
# that starts with one of these has not been written yet.
TEMPLATE_OPENINGS = (
    "what it computes:",
    "where it would sit",
    "the data it runs on",
    "what it is compared against",
    "the feasibility questions to answer",
    "evidence tier to stop at",
    "the unit in the agent's words",
    "every port group",
    "element types, packing",
    "names (as in",
    "everything the brief left open",
    "what bit-exact means",
    "the intended hierarchy",
    "for each question in the brief",
    "the researcher's request",
    "written by the agent, approved",
    "optional: what the costed unit holds",
)

LINKS = ("function", "accuracy", "cost", "behaviour", "projection")


@dataclass
class Document:
    path: Path
    exists: bool
    title: str = ""
    preamble: str = ""
    sections: dict[str, str] = field(default_factory=dict)  # normalised heading -> body
    headings: list[str] = field(default_factory=list)  # headings as written

    def section(self, *names: str) -> str | None:
        """Body of the first section whose heading matches one of ``names`` (numbering and
        case ignored; a name matches a heading that starts with it)."""
        for name in names:
            want = _norm(name)
            for key, body in self.sections.items():
                if key == want or key.startswith(want):
                    return body
        return None

    def written(self, *names: str) -> bool:
        body = self.section(*names)
        return body is not None and not is_template(body)


def _norm(heading: str) -> str:
    text = re.sub(r"^\s*(\d+[.)]?|[A-Z][.)])\s+", "", heading.strip())
    return re.sub(r"\s+", " ", text).strip().lower()


def is_template(body: str) -> bool:
    """Whether a section still holds the template (or nothing). "Unknown" is a stated
    answer, not a template: the brief contract accepts it for fields not known yet."""
    text = body.strip().lower()
    return not text or text.startswith(TEMPLATE_OPENINGS) or text in ("tbd", "todo")


def read(path: Path) -> Document:
    if not path.is_file():
        return Document(path, exists=False)
    doc = Document(path, exists=True)
    current: str | None = None
    lines: list[str] = []
    pre: list[str] = []

    def close() -> None:
        if current is not None:
            doc.sections[_norm(current)] = "\n".join(lines).strip()

    in_fence = False
    for raw in path.read_text().splitlines():
        if raw.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and raw.startswith("# ") and not doc.title:
            doc.title = raw[2:].strip()
            continue
        if not in_fence and raw.startswith("## "):
            close()
            current = raw[3:].strip()
            doc.headings.append(current)
            lines = []
            continue
        (lines if current is not None else pre).append(raw)
    close()
    doc.preamble = "\n".join(pre).strip()
    return doc


def first_paragraph(body: str | None) -> str:
    """The first paragraph of ``body`` on one line."""
    if not body:
        return ""
    para = body.strip().split("\n\n", 1)[0]
    return " ".join(line.strip() for line in para.splitlines())


def items(body: str | None) -> list[str]:
    """Numbered or bulleted items, continuation lines joined; plain paragraphs otherwise."""
    if not body:
        return []
    out: list[str] = []
    marker = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+(.*)$")
    found_marker = False
    after_blank = False
    for line in body.splitlines():
        m = marker.match(line)
        if m:
            found_marker = True
            out.append(m.group(1).strip())
        elif line.strip() and out and (line[0] in " \t" or not after_blank):
            out[-1] += " " + line.strip()  # a continuation line of the item
        after_blank = not line.strip()
    if found_marker:
        return out
    return [" ".join(p.split()) for p in body.split("\n\n") if p.strip()]


# --- brief -----------------------------------------------------------------------------


def questions(brief: Document) -> list[str]:
    body = brief.section("questions")
    if body is None or is_template(body):
        return []
    return items(body)


# --- contract --------------------------------------------------------------------------


def contract_status(contract: Document) -> str:
    """The text after ``Status:`` in the contract's preamble (bold markers removed), or ""."""
    m = re.search(r"Status:\s*(.+?)(?:\n\n|$)", contract.preamble, re.S)
    if not m:
        return ""
    text = " ".join(m.group(1).replace("**", "").split())
    return re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0].rstrip(".")


# The contract's Status vocabulary (docs/contracts/brief.md). Longest first: the word is
# matched whole, so "approved-by-agent" is never read as "approved".
STATUS_WORDS = ("approved-by-agent", "approved", "draft")


@dataclass
class ContractStatus:
    """``state`` is one of :data:`STATUS_WORDS`, ``"unclear"`` (a Status line whose first
    word is not in the vocabulary) or ``"missing"`` (no Status line). ``text`` is the
    status as written (bold removed, first sentence); ``line`` is ``Status: <text>``, the
    form the dossier quotes."""

    state: str
    text: str = ""
    line: str = ""

    @property
    def approved(self) -> bool:
        """The researcher approved the contract (the human gate is passed)."""
        return self.state == "approved"


def contract_state(contract: Document) -> ContractStatus:
    """Parse the contract's ``Status:`` line with the fixed vocabulary. The status word is
    the first word after ``Status:`` (bold or backticks around it are ignored) and must be
    followed by nothing, by punctuation (``(``, ``,``, ``;``, ``:``, ``.``, a dash) or by
    the end of the line: ``Status: **approved** (2026-11-20, ...)`` is approved;
    ``Status: approved by the agent`` is unclear (say ``approved-by-agent``)."""
    m = re.search(r"Status:(.*)$", contract.preamble, re.M)
    if not m:
        return ContractStatus("missing")
    text = contract_status(contract)
    line = f"Status: {text}"
    after = re.sub(r"[*`]", "", m.group(1)).strip()
    low = after.lower()
    for word in STATUS_WORDS:
        if low.startswith(word):
            rest = after[len(word):].lstrip()
            if not rest or rest[0] in "([,;:.\u2014\u2013" or rest.startswith("- "):
                return ContractStatus(word, text, line)
            break
    return ContractStatus("unclear", text, line)


def assumptions(contract: Document) -> tuple[list[str], list[str]]:
    """(provisional, other) assumption items of the contract's "Assumptions invented"
    section. Items are bullets, or sentences when the section is prose."""
    body = contract.section("assumptions invented", "assumptions")
    if body is None or is_template(body):
        return [], []
    found = items(body)
    if len(found) == 1:  # prose: split into sentences, keeping a parenthesis whole
        found = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", found[0]) if s.strip()]
    prov = [s for s in found if "provisional" in s.lower()]
    return prov, [s for s in found if s not in prov]


@dataclass
class StateItem:
    """One line of the state inventory: storage the algorithm implies, as a formula of the
    parameters (``N_BINS * CNT_W``), held in flip-flops or in a memory."""

    name: str
    formula: str  # as written (without the backticks)
    memory: bool = False  # True: a RAM or FIFO (``asp_ram_sdp``, ``asp_fifo``), not flops

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "formula": self.formula,
                "in": "memory" if self.memory else "flip-flops"}


@dataclass
class Expectation:
    """``about N times the baseline in `metric`, because ...``: a prediction, shown beside
    the measurement; a miss has no consequence."""

    text: str
    factor: float | None = None
    metric: str = ""
    because: str = ""
    # ``at NAME = V`` (or ``V1, V2``) before ``because``: the points it is about (1.1
    # amended); empty: every point
    where: dict[str, list[int | float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "factor": self.factor, "metric": self.metric,
                "because": self.because, **({"where": self.where} if self.where else {})}


@dataclass
class BoundaryState:
    """The optional ``## Boundary and state`` section of ``contract.md`` (brief.md 1.1):
    what the costed unit holds and what stays outside it, the slice of the real problem it
    is, a box diagram, the state inventory and expectations against the baseline."""

    inside: str = ""
    outside: str = ""
    slice: str = ""
    diagram: str = ""
    state: list[StateItem] = field(default_factory=list)
    expectations: list[Expectation] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # lines that could not be read

    def facts(self) -> list[tuple[str, str]]:
        """(label, text) of the boundary facts that are written, in order."""
        return [(label, text) for label, text in (("Inside the unit", self.inside),
                                                  ("Outside it", self.outside),
                                                  ("Slice", self.slice)) if text]

    def to_dict(self) -> dict[str, Any]:
        return {"inside": self.inside, "outside": self.outside, "slice": self.slice,
                "diagram": bool(self.diagram),
                "state": [s.to_dict() for s in self.state],
                "expectations": [e.to_dict() for e in self.expectations],
                "problems": list(self.problems)}


BOUNDARY_HEADINGS = ("boundary and state", "boundary & state")
_FACT = re.compile(r"^(inside|outside|slice|expectation|expected)\b[^:]{0,40}:\s*(.*)$", re.I)
_MEMORY_WORDS = re.compile(r"\b(memory|memories|ram|sram|bram|uram|lutram|asp_ram_sdp|"
                           r"asp_fifo|fifo)\b", re.I)
_FACTOR = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:times|×|x\b)", re.I)


def _plain(text: str) -> str:
    """One line without bold markers outside code spans (code spans kept as written)."""
    parts = re.split(r"(`[^`]*`)", text)
    return " ".join("".join(p if p.startswith("`") else p.replace("**", "")
                            for p in parts).split())


def _entries(body: str) -> tuple[list[str], list[list[str]], str]:
    """(entries, table rows, first fenced block) of a section body. An entry is a bullet
    or a paragraph line with its continuation lines joined; table rows are lists of
    cells (separator rows dropped)."""
    entries: list[str] = []
    rows: list[list[str]] = []
    fence: list[str] = []
    diagram = ""
    in_fence = False
    open_entry = False
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("```"):
            if in_fence and not diagram:
                diagram = "\n".join(fence)
            in_fence, fence, open_entry = not in_fence, [], False
            continue
        if in_fence:
            fence.append(line.rstrip())
            continue
        if not s:
            open_entry = False
            continue
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= {"-", ":", " "} for c in cells):
                rows.append(cells)
            open_entry = False
            continue
        m = re.match(r"^(?:[-*+]|\d+[.)])\s+(.*)$", s)
        if m:
            entries.append(m.group(1))
            open_entry = True
        elif open_entry and entries:
            entries[-1] += " " + s
        else:
            entries.append(s)
            open_entry = True
    return entries, rows, diagram


def _formula(text: str) -> str | None:
    m = re.search(r"`([^`]+)`", text)
    return m.group(1).strip() if m else None


def _expectation(text: str) -> Expectation:
    exp = Expectation(text)
    m = _FACTOR.search(text)
    if m:
        exp.factor = float(m.group(1).replace(",", ""))
    after_in = re.search(r"\bin\s+`([A-Za-z_][\w]*)`", text)
    any_tick = re.search(r"`([A-Za-z_][\w]*)`", text)
    exp.metric = (after_in or any_tick).group(1) if (after_in or any_tick) else ""
    because = re.search(r"\bbecause\b\s*(.*)$", text, re.I)
    exp.because = because.group(1).strip().rstrip(".") if because else ""
    claim = text[:because.start()] if because else text
    at = re.search(r"\bat\s+(.*)$", claim, re.I)
    if at:
        for m in _WHERE.finditer(at.group(1)):
            vals = [float(v) if "." in v else int(v) for v in re.split(r"\s*,\s*", m.group(2))]
            exp.where.setdefault(m.group(1), [])
            exp.where[m.group(1)] += [v for v in vals if v not in exp.where[m.group(1)]]
    return exp


def boundary_state(contract: Document) -> BoundaryState | None:
    """Parse the optional ``## Boundary and state`` section (brief.md 1.1). ``None`` when
    the contract has no such section, so a contract without it reads as before."""
    if not contract.exists:
        return None
    body = contract.section(*BOUNDARY_HEADINGS)
    if body is None or is_template(body):
        return None
    out = BoundaryState()
    entries, rows, out.diagram = _entries(body)
    for raw in entries:
        text = _plain(raw)
        m = _FACT.match(text)
        if m:
            label, value = m.group(1).lower(), m.group(2).strip()
            if label in ("expectation", "expected"):
                exp = _expectation(value)
                out.expectations.append(exp)
                if exp.factor is None or not exp.metric:
                    out.problems.append(
                        f"expectation not read (write `about N times the baseline in "
                        f"\\`metric\\`, because ...`): {value}")
            else:
                setattr(out, label, value)
            continue
        item = re.match(r"^([^:`]+):\s*(`[^`]+`.*)$", text)
        if item:
            formula = _formula(item.group(2)) or ""
            out.state.append(StateItem(item.group(1).strip().strip("`"), formula,
                                       bool(_MEMORY_WORDS.search(item.group(2)
                                                                 .replace(f"`{formula}`", "")))))
    if rows:
        head = [_plain(c).lower() for c in rows[0]]
        has_head = not any(_formula(c) for c in rows[0])
        f_col = next((j for j, h in enumerate(head) if re.search(r"bits|formula|size", h)),
                     None) if has_head else None
        w_col = next((j for j, h in enumerate(head) if re.match(r"(in|where|kind|storage|"
                                                                 r"held in)\b", h)),
                     None) if has_head else None
        for cells in rows[1:] if has_head else rows:
            cols = [f_col] if f_col is not None else range(1, len(cells))
            formula = next((_formula(cells[j]) for j in cols
                            if j < len(cells) and _formula(cells[j])), None)
            if not formula:
                continue
            where = cells[w_col] if w_col is not None and w_col < len(cells) else " ".join(
                c for j, c in enumerate(cells) if j != f_col and j)
            out.state.append(StateItem(_plain(cells[0]).strip("`"), formula,
                                       bool(_MEMORY_WORDS.search(where.replace(
                                           f"`{formula}`", "")))))
    return out


@dataclass
class PlanEntry:
    """One ``Q<n>:`` entry. ``link`` and ``tier`` are the entry's first ``link at tier``
    pair (else its first link word and first tier word, the reading before the brief.md
    1.1 amendment); ``pairs`` are every ``link at tier`` pair it names, in order (``Q2:
    function at `model`; accuracy at `eval```), or the one ``(link, tier)`` when it names
    no pair."""

    question: int
    text: str
    link: str | None
    tier: str | None
    metrics: list[str]
    pairs: list[tuple[str, str | None]] = field(default_factory=list)
    # whether ``metrics`` is the entry's "metrics `a`, `b`" clause (:func:`plan_metrics`,
    # the study-contract skill's grammar). False: the entry has no such clause and
    # ``metrics`` is every backticked name in it that is not a tier, which may be a module,
    # a unit or a file; a reader keeps only the names that are metric names.
    metrics_stated: bool = False


_LINK_WORD = re.compile(r"(?<![A-Za-z0-9_])`?(function|accuracy|cost|behaviou?r|projection)`?"
                        r"(?![A-Za-z0-9_])", re.I)


def plan_metrics(text: str, tiers: tuple[str, ...] | None = None) -> list[str]:
    """The backticked names after the word "metric(s)" in an evidence-plan entry, up to
    the end of that clause (";" or a sentence end): `metrics `lut`, `ff`; baseline ...`.
    Other backticked words (units, tiers, files, modules) are not metric names. The one
    reading of an entry's metrics clause, for the dossier and for `asp next`."""
    if tiers is None:
        from agentsparse.project.tiers import TIER_ORDER as tiers
    out: list[str] = []
    for m in re.finditer(r"\bmetrics?\b:?(.*?)(?:;|\.\s|\.$|$)", text, re.I):
        for name in re.findall(r"`([a-z][a-z0-9_]*)`", m.group(1)):
            if name not in tiers and name not in out:
                out.append(name)
    return out


def plan_pairs(seg: str, tiers: tuple[str, ...]) -> list[tuple[str, str]]:
    """The ``link at tier`` pairs of one evidence-plan entry, in order: a link word
    followed, in its clause (up to the next link word or ``;``), by ``at `tier```, with
    further tiers joined by ``and`` or commas (``cost at `route_asic` and `route_fpga```
    is two pairs). Backticks are optional; a tier word must be a tier name."""
    tier_re = r"`?([a-z_]+)`?"
    at = re.compile(rf"\bat\s+(?:the\s+)?{tier_re}((?:\s*(?:,\s*and|,|and|or)\s+{tier_re})*)",
                    re.I)
    more = re.compile(rf"(?:,\s*and|,|and|or)\s+{tier_re}", re.I)
    found = list(_LINK_WORD.finditer(seg))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(seg)
        span = seg[m.end():end].split(";", 1)[0]
        a = at.search(span)
        if a is None or a.group(1).lower() not in tiers:
            continue
        link = m.group(1).lower().replace("behavior", "behaviour")
        names = [a.group(1).lower()] + [t.lower() for t in more.findall(a.group(2) or "")]
        for t in names:
            if t in tiers and (link, t) not in out:
                out.append((link, t))
    return out


def evidence_plan(contract: Document, tiers: tuple[str, ...]) -> dict[int, PlanEntry]:
    """``Q<n>: ...`` entries of the contract's evidence plan (prose or table rows)."""
    body = contract.section("evidence plan")
    if body is None or is_template(body):
        return {}
    # An entry ends at the next Q<n>, and at the end of its paragraph or bullet: a
    # paragraph after the list must not leak into the last entry (its parameters
    # would read as the entry's points of interest).
    blocks: list[list[str]] = [[]]
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells and re.fullmatch(r"Q?\d+", cells[0]):
                blocks.append([f"Q{cells[0].lstrip('Q')}: " + " ".join(cells[1:])])
            continue
        if not stripped or re.match(r"[-*+]\s|\d+[.)]\s", stripped):
            blocks.append([])
        if stripped:
            blocks[-1].append(stripped)
    found = []
    for block in blocks:
        text = " ".join(" ".join(block).split())
        found += re.finditer(r"Q(\d+)\s*[:.]\s*(.*?)(?=\bQ\d+\s*[:.]|$)", text)
    out: dict[int, PlanEntry] = {}
    for m in found:
        n, seg = int(m.group(1)), m.group(2).strip()
        low = seg.lower().replace("behavior", "behaviour")
        link = next((w for w in re.findall(r"[a-z]+", low) if w in LINKS), None)
        ticked = re.findall(r"`([^`]+)`", seg)
        words = re.findall(r"[a-z_]+", low)
        tier = next((w for w in ticked + words if w in tiers), None)
        stated = plan_metrics(seg, tiers)
        metrics = stated or [t for t in ticked
                             if t not in tiers and re.fullmatch(r"[a-z][a-z0-9_]*", t)]
        pairs: list[tuple[str, str | None]] = list(plan_pairs(seg, tiers))
        if pairs:
            # an entry naming its pairs: the first pair is its link and tier (the old reading
            # took the first link word and the first tier word, which may not go together)
            link, tier = pairs[0]
        elif link:
            pairs = [(link, tier)]
        out[n] = PlanEntry(n, seg, link, tier, metrics, pairs, bool(stated))
    return out


# A line of the evidence plan that starts with a question's name (bullet, number, bold or
# table cell before it): ``- Q3 (amendment): ...``, ``**Q3** - ...``, ``| Q3 | ...``.
_Q_LINE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+|\|\s*)?\**\s*Q(\d+)(?![0-9])", re.I)


#: why an entry that reads as ``Q<n>:`` but names no pair is unreadable (dossier, asp next)
NO_PAIR = ("the evidence plan's entry names no `<link> at `<tier>`` pair (link `function`, "
           "`accuracy`, `cost`, `behaviour` or `projection`)")


def plan_unreadable(contract: Document, tiers: tuple[str, ...]) -> dict[int, str]:
    """The questions whose line in the evidence plan :func:`evidence_plan` cannot read: a
    line that starts with ``Q<n>`` but yields no ``Q<n>:`` entry (``- Q3 (amendment):
    ...``, ``Q3 -- ...``). Question -> why, quoting the line's start. A reader shows such a
    question as unreadable, never as "no evidence yet"."""
    body = contract.section("evidence plan")
    if body is None or is_template(body):
        return {}
    read = evidence_plan(contract, tiers)
    out: dict[int, str] = {}
    for line in body.splitlines():
        m = _Q_LINE.match(line.strip())
        if m is None:
            continue
        n = int(m.group(1))
        if n in read or n in out:
            continue
        start = " ".join(line.strip().split())
        start = start if len(start) <= 60 else start[:57] + "..."
        out[n] = (f"the evidence plan's line \"{start}\" does not read as `Q{n}: <link> "
                  f"at `<tier>``")
    return out


_WHERE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
                    r"(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)*)(?!\d|\.\d)")


# The entry's baseline clause, ``baseline: ...`` up to the next ``;``, the end of a
# parenthesis or sentence, or the ``expected:`` clause: it describes the baseline, so a
# ``NAME = V`` in it is not a point the question is answered at.
_BASELINE_CLAUSE = re.compile(r"(?<![A-Za-z0-9_-])baseline\s*:[^;)]*?(?=;|\)|\.\s|\.$|"
                              r"\bexpected\s*:|$)", re.I)


def plan_where(text: str, names: set[str]) -> dict[str, list[int | float]]:
    """The points of interest an evidence-plan entry names: ``NAME = V`` or
    ``NAME = V1, V2, V3`` for a parameter ``NAME`` the records carry (``at N_IN = 5632``,
    ``K = 704, 1056, 1408``). Empty when it names none. The entry's ``baseline: ...``
    clause is left out: ``baseline: SATURATE = 0`` describes the baseline, and reading it
    as the question's point would hide every candidate record."""
    out: dict[str, list[int | float]] = {}
    text = _BASELINE_CLAUSE.sub(" ", text)
    for m in _WHERE.finditer(text):
        if m.group(1) not in names:
            continue
        vals = [float(v) if "." in v else int(v) for v in re.split(r"\s*,\s*", m.group(2))]
        out.setdefault(m.group(1), [])
        out[m.group(1)] += [v for v in vals if v not in out[m.group(1)]]
    return out


# --- walkthrough and decisions ----------------------------------------------------------


def walkthrough_sections(walk: Document) -> list[str]:
    return [h.strip().strip("`") for h in walk.headings]


@dataclass
class Decision:
    date: str
    title: str
    body: str = ""


def decisions(doc: Document) -> list[Decision]:
    out = []
    for h in doc.headings:
        m = re.match(r"(\d{4}-\d{2}-\d{2})\s*[:\-—]\s*(.*)", h)
        if m:
            out.append(Decision(m.group(1), m.group(2).strip(), doc.sections.get(_norm(h), "")))
    return out


# --- written answers ---------------------------------------------------------------------

_ANSWER = re.compile(r"answer\s*:?\s*q(\d+)\b", re.I)


def answers(doc: Document) -> dict[int, str]:
    """``## Answer: Q<n>`` sections of ``doc`` (decisions.md or verdict.md): question
    number -> the section's text. The first section for a question wins."""
    out: dict[int, str] = {}
    for h in doc.headings:
        m = _ANSWER.match(h.strip())
        if m and int(m.group(1)) not in out:
            out[int(m.group(1))] = doc.sections.get(_norm(h), "").strip()
    return out


# A record id, or a bare hex word that may be an id's suffix (resolved against the records).
ID_TOKEN = re.compile(r"`?(?<![0-9A-Za-z-])([0-9]{8}T[0-9]{6}-[0-9a-f]{4,}|[0-9a-f]{4,})"
                      r"(?![0-9A-Za-z])`?")
