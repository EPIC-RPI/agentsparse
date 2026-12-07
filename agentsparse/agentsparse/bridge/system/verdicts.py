"""The system check's verdict phrases, one set for the checker that writes them
(``check.py``), the record that carries them in its note (``record.py``) and the readers
that list them (``asp next``, the dossier): a reworded verdict changes every reader with it
(review of 2026-11-27: the phrases were literals in three files).

``PASS`` (exit 0) and ``FAIL`` / ``NO VERDICT`` (exit 1) are the hard verdicts. Every
phrase of :data:`SOFT` is exit 3: a pass that leaves something unshown
(docs/system-check.md, "How a study reaches exit 0"); its record stays ``ok: true`` with
the verdict in its note.
"""

from __future__ import annotations

import re

PASS = "PASS"
FAIL = "FAIL"
NO_VERDICT = "NO VERDICT"

SUBSET = "PASS ON A SUBSET"  # "PASS ON A SUBSET (steps a-b of N)"
SENSITIVITY = "SENSITIVITY NOT SHOWN"  # "... for: <controls>" or "for: no control was run"
LOOSE = "DECLARATIONS LOOSE"  # "... at: <quantisers>"
FORCED = "FORCED TOKENS"  # "FORCED TOKENS (n of N steps)"
RULE_NOT_EXERCISED = "ROUNDING RULE NOT EXERCISED"  # "... at: <quantisers>"
RULE_DECLARED = "ROUNDING RULE BY DECLARED EVIDENCE"  # "... at: <quantisers>"
SELF_CALIBRATED = "TOLERANCES SELF-CALIBRATED"
GAPS = "PASS WITH GAPS"  # an optional probe missing, a control not applied, ...

FOR, AT = "for:", "at:"  # how a qualifier names what it is about
QUALIFIERS_JOIN = "; "  # between qualifiers (a list inside one is joined with ", ")
# How a record note's body starts after "<verdict>: " (record.build): a teacher-forced
# check, or a pair compared byte for byte.
BODIES = ("teacher-forced check of ", "two runs compared byte for byte")
SUBSET_LEAD = "SUBSET:"  # the record note's lead for a subset ("SUBSET: a-b of N checked")
GAPS_TAIL = "gaps:"  # the record note's list of the gaps ("...; gaps: <g1>; <g2>")

# In the order the checker joins them.
SOFT = (SUBSET, SENSITIVITY, LOOSE, FORCED, RULE_NOT_EXERCISED, RULE_DECLARED,
        SELF_CALIBRATED, GAPS)


def qualifier(phrase: str, about: str = "", *, lead: str = "") -> str:
    """One qualifier as the checker writes it: ``PHRASE for: x`` / ``PHRASE at: x`` (lead
    :data:`FOR` or :data:`AT`), ``PHRASE (x)`` without a lead, or the bare phrase."""
    if lead:
        return f"{phrase} {lead} {about}"
    return f"{phrase} ({about})" if about else phrase


def split(verdict: str) -> dict[str, str]:
    """A soft verdict's qualifiers, phrase -> what it names (``"PASS ON A SUBSET (steps
    0-3 of 8); SENSITIVITY NOT SHOWN for: a:b"`` -> ``{SUBSET: "steps 0-3 of 8",
    SENSITIVITY: "a:b"}``); ``{}`` for a hard verdict."""
    text = verdict.removeprefix(f"{PASS}, ")
    out: dict[str, str] = {}
    for part in text.split(QUALIFIERS_JOIN):
        for phrase in SOFT:
            if part.startswith(phrase):
                rest = part[len(phrase):].strip()
                for lead in (FOR, AT):
                    if rest.startswith(lead):
                        rest = rest[len(lead):].strip()
                if rest.startswith("(") and rest.endswith(")"):
                    rest = rest[1:-1]
                out[phrase] = rest
                break
    return out


def of_note(note: str) -> str:
    """The check's verdict inside a record note (``<leads><verdict>: <body>...``,
    record.build), ``""`` when the note holds none. For a record without
    ``tools.system_verdict`` (written before 2026-11-27, which carries the verdict itself).
    The leads repeat quantiser and control names, which may contain ``PASS``
    (``PASSTHRU_q``, ``layer=PASS1``), so the verdict starts only at a ``PASS`` that opens
    the note or follows ``"; "`` and is followed by ``,``, `` ON``, `` WITH`` or the
    verdict's end (review of 2026-11-27: the first ``PASS`` anywhere was taken)."""
    for body in BODIES:
        i = note.find(f": {body}")
        if i >= 0:
            head = note[:i]
            for m in _VERDICT_START.finditer(head):
                return head[m.start(1):]
            return ""
    return ""


# a verdict's start in a note head: PASS at the start or after "; ", then ",", " ON",
# " WITH" or the end of the head
_VERDICT_START = re.compile(r"(?:^|; )(PASS)(?=,| ON | WITH |$)")
VERDICT_TOOL = "system_verdict"  # tools key of a record that carries its verdict (new)


def of_record(rec: dict) -> str:
    """A system-check record's verdict: ``tools.system_verdict`` when the record carries
    it (records written since 2026-11-27), else read from its note (:func:`of_note`)."""
    v = (rec.get("tools") or {}).get(VERDICT_TOOL)
    return str(v) if v else of_note(str(rec.get("note") or ""))
