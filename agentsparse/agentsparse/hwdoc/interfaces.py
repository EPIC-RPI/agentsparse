"""Port groups from the ``Interfaces:`` header tag, checked against the elaborated ports.

The tag is prose (hardware-style S2: port groups separated by ``;``). A group is the set of
ports it names: identifiers that are ports of the module, and globs (``m_ar*``, ``cfg_*``)
over them. The tag never supplies structure: a group only decides which port rows may be
drawn as one interface edge, and only when the elaborated connections agree (every port
of the group goes to the same peer). Identifiers that look like signal names (lower case
with an underscore) but are no port are reported, as are ports the tag never names. A
note in parentheses after a group's ports is prose (``room (free entries, from
credit_bank)`` names a module, not a port), so its words are not reported; a note that
is all a group has (``sel (sel_en, sel_idx)``) is its port list and is checked.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

# A glob is a name followed by ``*`` and then no name character (``m_ar* (AXI``), so a
# product written in the prose (``r*cfg_chunks``) is not read as one.
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\*(?![A-Za-z0-9_]))?")
_SIGNAL_LIKE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)+\*?$")
MAX_LABEL_WORDS = 3


# clock and reset ports: never in a port group, never drawn as a wire
GLOBAL = re.compile(r"^(clk|clk_\w+|\w+_clk|rst_n|\w+_rst_n|rst|reset|ap_rst_n)$")


@dataclass
class Group:
    name: str
    ports: list[str]
    text: str
    glob: bool = False


@dataclass
class Check:
    groups: list[Group] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)  # signal-like names that are no port
    unlisted: list[str] = field(default_factory=list)  # ports no group names


def _common_prefix(names: list[str]) -> str:
    parts = [n.split("_") for n in names]
    out = []
    for words in zip(*parts, strict=False):
        if len(set(words)) != 1:
            break
        out.append(words[0])
    if out and len(out) == min(len(p) for p in parts):
        out = out[:-1]  # a prefix equal to a whole name is that port, not a group name
    return "_".join(out)


def split_groups(items: list[str]) -> list[str]:
    """The tag's groups: split at ``;`` outside parentheses (a note in parentheses may hold
    a ``;``). ``items`` is the tag as lint splits it (at every ``;``)."""
    text = "; ".join(i.strip() for i in items)
    out, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == ";" and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    out.append("".join(cur).strip())
    return [g for g in out if g]


def _depths(text: str) -> list[int]:
    out, depth = [], 0
    for ch in text:
        if ch == ")":
            depth = max(0, depth - 1)
        out.append(depth)
        if ch == "(":
            depth += 1
    return out


def parse(groups_text: list[str], ports: list[str], ignore: set[str] | None = None) -> Check:
    """Groups of ``ports`` named by each ``;``-separated item of the tag."""
    ignore = ignore or set()
    groups_text = split_groups(groups_text)
    portset = set(ports)
    chk = Check()
    claimed: set[str] = set()
    for text in groups_text:
        # Ports named outside parentheses make the group; a note in parentheses only
        # counts when it is all there is (``sel (sel_en, sel_idx, sel_x)``).
        depth_at = _depths(text)
        outer: list[str] = []
        inner: list[str] = []
        lead: list[str] = []
        glob: str | bool = False
        noted: list[str] = []  # signal-like words in a note: reported only if it is the list
        for m in _IDENT.finditer(text):
            tok = m.group(0)
            bucket = outer if depth_at[m.start()] == 0 else inner
            if tok.endswith("*"):
                hits = [p for p in ports if fnmatch.fnmatchcase(p, tok)]
                if hits:
                    glob = glob or tok
                    bucket += [h for h in hits if h not in bucket]
                elif _SIGNAL_LIKE.match(tok):
                    (chk.unknown if bucket is outer else noted).append(tok)
                continue
            if tok in portset:
                if tok not in bucket:
                    bucket.append(tok)
                continue
            if not outer and not inner and len(lead) < MAX_LABEL_WORDS + 1:
                lead.append(tok)
            if _SIGNAL_LIKE.match(tok) and tok not in ignore:
                (chk.unknown if bucket is outer else noted).append(tok)
        if not outer:
            chk.unknown += noted
        members = outer or inner
        members = [p for p in members if p not in claimed]
        claimed.update(members)
        if not members:
            continue
        chk.groups.append(Group(_name(text, lead, members, glob), members, text.strip(),
                                bool(glob)))
    chk.unlisted = [p for p in ports if p not in claimed and p not in ignore]
    chk.unknown = sorted(set(chk.unknown))
    return chk


# ``<label> [<kind>]: port, ...``: the kind (hardware-style group grammar) is not the name
_LABELLED = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _-]{0,40}?)\s*(?:\[[^\]]*\])?\s*:\s+\S")


def _name(text: str, lead: list[str], members: list[str], glob: str | bool) -> str:
    """A short label: the words before the first port (``activation read port``, ``sel``),
    else the members' common prefix (``req``, ``m_ar*``), else the first members."""
    m = _LABELLED.match(text)  # ``<label>: port, port (note)``, the proposed grammar
    if m and m.group(1).strip() not in members:
        return m.group(1).strip()
    head = text.split("(")[0]
    if lead and len(lead) <= MAX_LABEL_WORDS and all(w in head for w in lead):
        first = text.find(members[0])
        if first < 0 or all(text.find(w) < first for w in lead):
            return " ".join(lead)
    if isinstance(glob, str) and text.strip().startswith(glob):
        return glob  # the group is written as a glob: ``m_ar*``
    prefix = _common_prefix(members) if len(members) > 1 else ""
    if len(prefix) >= 2 or (prefix and glob):
        return prefix + ("_*" if glob or len(prefix) < 2 else "")
    shown = "/".join(members[:3])
    return shown + ("/…" if len(members) > 3 else "")
