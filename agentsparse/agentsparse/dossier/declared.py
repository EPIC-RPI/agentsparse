"""What the dossier shows, declared in ``study.toml`` instead of read from prose, and two
guards on what it prints.

``[dossier]`` (optional; no record reads it)::

    [dossier]
    axes       = ["K"]           # the trade-off table's row parameters, in order (at most
                                 # two; [] = one row): replaces the evidence-plan scraping
    replicates = ["call"]        # parameters naming a replicate (a call, a frame, a seed):
                                 # never a row; a column shows one value and names the rest
    units      = ["a", "b"]      # the units the trade-off table is about (default:
                                 # [study] units, else [study] top); with two or more
                                 # present, the unit is the first axis
    fixed      = { LANES = 64 }  # with axes: parameters held (a record stating another
                                 # value is left out of the table)
    links      = ["cost", "behaviour"]  # the links the trade-off table's columns read
                                 # (default: all); a declared table shows the others

    [[dossier.tables]]           # a table of records, one row per point
    title     = "Perplexity against bytes read"
    metrics   = ["bytes_per_token_kv_head", "ppl"]   # columns; a record carries all
    rows      = ["mode", "tiers"]      # the parameters that name a row
    link      = "accuracy"             # optional: only records of this link
    where     = { gqa = "shared" }     # optional: only records at these values
    without   = ["softmax"]            # optional: only records that do not state these
    replicates = ["seed"]              # optional: averaged within a row (n shown)
    max_rows  = 30                     # optional (default 30): the rest in the audit
    match     = "bytes_per_token_kv_head"  # optional: each row against the baseline
                                           # nearest in this metric
    baselines = [{ label = "dense", variant = "dense" },
                 { label = "8-bit pages", params = { tiers = "8:16" } }]

A baseline entry picks records by ``variant`` and / or ``params``; a baseline record
(``role: baseline``) is one too whatever its params. Baseline rows come first.

The guards: :func:`scrub_paths` keeps host paths (``/data/...``, ``/home/...``) out of the
generated documents, and :func:`verdict_numbers` flags a number the author states beside
a record id that is not that record's number, or not the active record's.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.project.tiers import when

from . import present
from .evidence import fmt, is_dirty

Row = dict[str, Any]
MAX_ROWS = 30


class DeclarationError(ValueError):
    """A ``[dossier]`` table of study.toml that cannot be read."""


@dataclass
class Baseline:
    label: str
    variant: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def picks(self, r: Row) -> bool:
        if self.variant is not None and r.get("variant") != self.variant:
            return False
        p = r.get("params", {})
        return all(p.get(k) == v for k, v in self.params.items())


@dataclass
class TableSpec:
    title: str
    metrics: list[str]
    rows: list[str]
    link: str | None = None
    where: dict[str, Any] = field(default_factory=dict)
    without: list[str] = field(default_factory=list)
    replicates: list[str] = field(default_factory=list)
    max_rows: int = MAX_ROWS
    match: str | None = None
    baselines: list[Baseline] = field(default_factory=list)


@dataclass
class Config:
    axes: list[str] | None = None  # None: not declared (the evidence plan decides)
    replicates: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    tables: list[TableSpec] = field(default_factory=list)
    fixed: dict[str, Any] = field(default_factory=dict)
    links: list[str] = field(default_factory=list)


def _strs(v: Any, where: str) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise DeclarationError(f"{where} must be a list of names")
    return list(v)


def config(raw: dict[str, Any]) -> Config:
    """The ``[dossier]`` table of a parsed study.toml (empty when absent)."""
    d = raw.get("dossier")
    if d is None:
        return Config()
    if not isinstance(d, dict):
        raise DeclarationError("[dossier] must be a table")
    axes = _strs(d["axes"], "[dossier] axes") if "axes" in d else None
    if axes is not None and len(axes) > 2:
        raise DeclarationError("[dossier] axes names at most two row parameters")
    tables = []
    for k, t in enumerate(d.get("tables") or []):
        at = f"[[dossier.tables]] #{k + 1}"
        if not isinstance(t, dict) or not t.get("metrics") or "rows" not in t:
            raise DeclarationError(f"{at} needs `metrics` and `rows`")
        bases = []
        for b in t.get("baselines") or []:
            if not isinstance(b, dict) or not b.get("label"):
                raise DeclarationError(f"{at}: a baseline is {{ label = ..., variant = ... "
                                       "and / or params = {...} }")
            bases.append(Baseline(str(b["label"]), b.get("variant"), dict(b.get("params") or {})))
        tables.append(TableSpec(
            str(t.get("title") or ", ".join(t["metrics"])), _strs(t["metrics"], at),
            _strs(t["rows"], at), t.get("link"), dict(t.get("where") or {}),
            _strs(t.get("without"), at), _strs(t.get("replicates"), at),
            int(t.get("max_rows", MAX_ROWS)), t.get("match"), bases))
    fixed = d.get("fixed") or {}
    if not isinstance(fixed, dict):
        raise DeclarationError("[dossier] fixed must be a table { NAME = value }")
    return Config(axes, _strs(d.get("replicates"), "[dossier] replicates"),
                  _strs(d.get("units"), "[dossier] units"), tables, dict(fixed),
                  _strs(d.get("links"), "[dossier] links"))


# -- declared tables -------------------------------------------------------------------------


@dataclass
class TableRow:
    label: str
    role: str  # "baseline" or "candidate"
    values: dict[str, float]  # metric -> mean over the row's records
    ids: list[str]
    n: int
    against: str = ""  # match: the baseline row this one is compared with
    delta: dict[str, float] = field(default_factory=dict)  # metric -> value - baseline's


@dataclass
class Table:
    spec: TableSpec
    rows: list[TableRow]
    left_out: int = 0  # rows past max_rows


def _value(r: Row, m: str) -> float | None:
    v = (r.get("metrics", {}).get(m) or {}).get("value")
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def build_table(spec: TableSpec, rows: list[Row]) -> Table:
    """The declared table over ``rows`` (the dossier's ok records)."""
    picked = []
    for r in rows:
        p = r.get("params", {})
        if spec.link and r.get("link") != spec.link:
            continue
        base = next((b for b in spec.baselines if b.picks(r)), None)
        is_base = base is not None or r.get("role") == "baseline"
        # where / without hold for every row but a baseline record (role: baseline), which
        # is often a reference without the candidates' parameters (a dense model)
        if r.get("role") != "baseline" and (
                any(p.get(k) != v for k, v in spec.where.items())
                or any(p.get(k) is not None for k in spec.without)):
            continue
        need = spec.metrics if not is_base else spec.metrics[-1:]
        if any(_value(r, m) is None for m in need):
            continue
        if base is None and r.get("role") == "baseline":
            label = str(r.get("variant") or "baseline")
        elif base is not None:
            label = base.label
        else:
            label = ", ".join(f"{k} = {fmt(p[k])}" for k in spec.rows
                              if p.get(k) is not None) or str(r.get("variant") or r.get("unit"))
        picked.append((label, "baseline" if is_base else "candidate", r))
    # a row is one tier and one kind of number: an estimate and a measurement of the same
    # point (csynth's est_hls beside Vivado's synth_fpga) are two rows, never one mean
    # (an asp fit record measures the whole kernel: a kind of its own, said in the label)
    def kind(r: Row) -> tuple[Any, bool, bool]:
        return (r.get("tier"), bool(r.get("estimated")),
                bool((r.get("tools") or {}).get("fit")))

    kinds = {kind(r) for _, _, r in picked}
    groups: dict[tuple[str, str], list[Row]] = {}
    for label, role, r in picked:
        if len(kinds) > 1:
            _, est, fit = kind(r)
            label += f" · `{r.get('tier')}`" + (" (estimated)" if est else "") + (
                " (`asp fit`: the whole kernel)" if fit else "")
        groups.setdefault((label, role), []).append(r)
    # a re-run of one point (the same parameters, a declared replicate's value included)
    # is the same number again, not a replicate: the latest record of each point takes
    # part, and the mean is over replicates and over points that share the row's label
    def point(r: Row) -> tuple[Any, ...]:
        return (r.get("unit"), r.get("variant"), r.get("role"), r.get("workload"),
                r.get("link"), r.get("tier"),
                json.dumps(r.get("params") or {}, sort_keys=True, default=str))

    out: list[TableRow] = []
    for (label, role), every in groups.items():
        latest: dict[tuple[Any, ...], Row] = {}
        for r in every:  # a clean record before a later one from a modified tree
            k = point(r)
            if k not in latest or (not is_dirty(r), when(r)) >= (not is_dirty(latest[k]),
                                                                 when(latest[k])):
                latest[k] = r
        rs = [r for r in every if latest[point(r)] is r]
        vals = {}
        for m in spec.metrics:
            xs = [x for x in (_value(r, m) for r in rs) if x is not None]
            if xs:
                vals[m] = sum(xs) / len(xs)
        out.append(TableRow(label, role, vals, [r["id"] for r in rs], len(rs)))
    first = spec.metrics[0]
    out.sort(key=lambda t: (t.role != "baseline", t.values.get(first, math.inf), t.label))
    if spec.match:
        bases = [t for t in out if t.role == "baseline" and spec.match in t.values]
        for t in out:
            if t.role == "baseline" or spec.match not in t.values or not bases:
                continue
            near = min(bases, key=lambda b: abs(b.values[spec.match] - t.values[spec.match]))
            t.against = near.label
            t.delta = {m: t.values[m] - near.values[m] for m in spec.metrics
                       if m in near.values and m in t.values and m != spec.match}
    n_base = sum(1 for t in out if t.role == "baseline")
    keep = max(spec.max_rows, n_base)
    return Table(spec, out[:keep], max(0, len(out) - keep))


def _num_text(v: float) -> str:
    """A table number: thousands separators from 1,000, else four significant digits."""
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:+.4g}" if v < 0 else fmt(float(f"{v:.4g}"))


def header(m: str) -> str:
    pm = present.BY_NAME.get(m)
    return pm.header() if pm is not None else m


def render(doc: Any, t: Table, anchor: str, more: str = "",
           marks: dict[str, set[str]] | None = None) -> None:
    """``t`` into ``doc`` (a :class:`~.doc.Doc`): a heading, the table, a note. ``marks``:
    marker kind (``stale``, ``dirty``: :data:`.present.MARKERS`) -> the record ids it
    marks; a row holding one of them carries the marker beside its records."""
    spec = t.spec
    doc.h(3, spec.title, anchor)
    if not t.rows:
        doc.p("*No record matches this declared table (study.toml `[[dossier.tables]]`).*",
              "empty")
        return
    head = ["Point"] + [header(m) for m in spec.metrics]
    if spec.match:
        head.append(f"Against the baseline nearest in {header(spec.match)}")
    head.append("Records")
    body = []
    used: list[str] = []
    for row in t.rows:
        cells = [("**Baseline:** " if row.role == "baseline" else "") + row.label]
        for m in spec.metrics:
            cells.append(_num_text(row.values[m]) if m in row.values else "")
        if spec.match:
            cells.append("" if not row.against else row.against + ": " + ", ".join(
                f"{header(m)} {'+' if d >= 0 else '-'}{_num_text(abs(d))}"
                for m, d in row.delta.items()))
        ids = " ".join(f"{{rec:{i}}}" for i in row.ids[:3]) + (
            f" (+{len(row.ids) - 3})" if len(row.ids) > 3 else "")
        kinds = [kind for kind, held in (marks or {}).items()
                 if any(i in held for i in row.ids)]
        used += [k for k in kinds if k not in used]
        flags = "".join(f"{{mark:{kind}}}" for kind in kinds)
        cells.append(ids + (f", mean of {row.n}" if row.n > 1 else "") + flags)
        body.append(cells)
    tab = doc.table(head, body)
    tab.numeric = list(range(1, 1 + len(spec.metrics)))
    note = ("*Declared in study.toml `[[dossier.tables]]`: rows by "
            + (", ".join(f"`{k}`" for k in spec.rows) or "variant")
            + (", " + ", ".join(f"`{k}` = {fmt(v)}" for k, v in spec.where.items())
               if spec.where else "")
            + (f"; replicates averaged ({', '.join(spec.replicates)})" if spec.replicates
               else "") + ".")
    if t.left_out:
        note += f" {t.left_out} more row(s){more}."
    if used:
        note += " Marks: " + "; ".join(f"{present.MARKERS[k][0]} {present.MARKERS[k][1]}"
                                       for k in used if k in present.MARKERS) + "."
    doc.p(note + "*", "small")


# -- guards ----------------------------------------------------------------------------------

_HOST_PATH = re.compile(
    r"(?<![\w:/.~-])(/(?:home|data|tmp|scratch|mnt|opt|srv|var|nfs|net|Users|work)"
    r"(?:/[^\s`'\"()\[\]{}<>|,;]+)+)")


def scrub_paths(text: str, root: Path) -> str:
    """``text`` with absolute host paths removed: one inside the study becomes relative to
    it, any other its last two components after ``…/`` (a capture directory under
    ``/data/<user>/...`` says which capture, not whose disk); this machine's host names
    become ``<host>`` (records made before 2026-11-24 may carry them)."""
    roots = {str(Path(root)), str(Path(root).resolve())}

    def sub(m: re.Match[str]) -> str:
        path = m.group(1).rstrip(".:")
        tail = m.group(1)[len(path):]
        for r in roots:
            if path == r:
                return "." + tail
            if path.startswith(r + "/"):
                return path[len(r) + 1:] + tail
        parts = [p for p in path.split("/") if p]
        return "…/" + "/".join(parts[-2:]) + tail

    from agentsparse.results.records import without_host_names

    return without_host_names(_HOST_PATH.sub(sub, text))


# a number with a unit word the record's metrics name: 102,222 LUT; WNS +0.165 ns
_NUM = r"[+-]?\d[\d,]*(?:\.\d+)?"
_UNIT_AFTER = {"LUT": "lut", "LUTs": "lut", "FF": "ff", "FFs": "ff", "DSP": "dsp",
               "DSPs": "dsp", "BRAM": "bram_tiles", "URAM": "uram"}
_NUM_UNIT = re.compile(rf"(?<![\w.])({_NUM})\s*(LUTs?|FFs?|DSPs?|BRAM|URAM)\b")
_WNS = re.compile(rf"\bWNS\s*\**\s*({_NUM})\s*ns")


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def stated_numbers(text: str) -> list[tuple[str, float, str, int]]:
    """(metric, value, as written, position) for each number with a unit word in
    ``text``."""
    out = [(_UNIT_AFTER[m.group(2)], _num(m.group(1)), f"{m.group(1)} {m.group(2)}",
            m.start()) for m in _NUM_UNIT.finditer(text)]
    out += [("wns_ns", _num(m.group(1)), f"WNS {m.group(1)} ns", m.start())
            for m in _WNS.finditer(text)]
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-9, 5e-4 * max(abs(a), abs(b)))


def _same_point(a: Row, b: Row) -> bool:
    keys = ("unit", "tier", "link", "role", "variant", "harness")
    return all(a.get(k) == b.get(k) for k in keys) and \
        {k: v for k, v in a.get("params", {}).items()} == \
        {k: v for k, v in b.get("params", {}).items()}


def active_record(r: Row, rows: list[Row]) -> Row:
    """The newest ok record at ``r``'s point (unit, tier, link, role, variant, params):
    the one the dossier's tables show; ``r`` itself when it is the newest."""
    same = [x for x in rows if x.get("ok") and _same_point(x, r)]
    return max(same, key=when) if same else r


FOLLOWS = 12  # characters between a number and a citation that names its source


def _sentence(text: str, at: int) -> tuple[int, int]:
    start = max(text.rfind(". ", 0, at), text.rfind("\n", 0, at)) + 1
    ends = [e for e in (text.find(". ", at), text.find("\n", at)) if e >= 0]
    return start, min(ends) if ends else len(text)


def verdict_numbers(text: str, cite_ids: list[tuple[str, int]], by_id: dict[str, Row],
                    rows: list[Row], short: dict[str, str],
                    history: set[str] | None = None) -> list[str]:
    """Problems with numbers ``text`` states beside a record it cites. ``cite_ids``: the
    full id and where the citation sits in ``text``. A number with a unit word a record's
    metrics name (``102,222 LUT``, ``WNS +0.165 ns``) belongs to the nearest citation in
    its sentence; it must be that record's number, and that record must be the active one
    at its point (the newest ok record of the same unit, tier, link, role, variant and
    params), or the active record's number is named. ``history``: ids cited as history
    (records superseded by a later design revision): checked against their own numbers
    only, as a failed run cited as a negative result is."""
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for metric, value, written, pos in stated_numbers(text):
        lo, hi = _sentence(text, pos)
        end = pos + len(written)
        inside = [(at, rid) for rid, at in cite_ids if lo <= at < hi]
        if len({rid for _, rid in inside}) > 1:
            # several records cited in one sentence ("candidate 1,466 LUT (`a`); baseline
            # 989 LUT (`b`)"): a number belongs to a citation of its own clause, when its
            # clause has one (2026-11-29: 989 was read as `a`'s and warned of)
            c_lo = max(text.rfind(";", lo, pos), lo - 1) + 1
            c_hi = text.find(";", end, hi)
            c_hi = hi if c_hi < 0 else c_hi
            clause = [(at, rid) for at, rid in inside if c_lo <= at < c_hi]
            if clause:
                inside = clause
        # `102,222 LUT (`id`)`: a citation right after the number is its source; else the
        # nearest one before it in the sentence (`(`id`): 102,222 LUT, 52,048 FF`)
        after = [(at, rid) for at, rid in inside if 0 <= at - end <= FOLLOWS]
        before = [(at, rid) for at, rid in inside if at < pos]
        if after:
            rid = min(after)[1]
        elif before:
            rid = max(before)[1]
        elif inside:
            rid = min(inside)[1]
        else:
            continue
        r = by_id.get(rid)
        own = _value(r, metric) if r is not None else None
        if r is None or own is None or (rid, written) in seen:
            continue
        seen.add((rid, written))
        name = short.get(rid, rid)
        # a fit record measures the whole kernel (``lut``) and the unit's own share
        # (``unit_lut``, ``unit_ff``, ...): either is a correct citation
        share = _value(r, f"unit_{metric}")
        if not _close(own, value) and share is not None and _close(share, value):
            metric, own = f"unit_{metric}", share
        if not _close(own, value):
            problems.append(f"it states {written} beside `{name}`, which records "
                            f"{_num_text(own)}" + (
                                f" (the unit's own share, unit_{metric}: "
                                f"{_num_text(share)})" if share is not None else ""))
            continue
        if not r.get("ok") or rid in (history or ()):
            continue  # a failed run cited as a negative result is history, not the number
        act = active_record(r, rows)
        newer = _value(act, metric)
        if act["id"] != rid and newer is not None and not _close(newer, value):
            problems.append(f"it states {written} from `{name}`, but the active record at "
                            f"that point, `{short.get(act['id'], act['id'])}`, records "
                            f"{_num_text(newer)}")
    return problems
