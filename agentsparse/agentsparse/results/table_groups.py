"""Records grouped over a replicate parameter (``asp results table --group-by seed --agg
mean,min,max``): one row per design point, each metric as its mean, minimum and maximum
over the replicates, with their count ``n``.

A group is the records equal in everything that names a design point (unit, role, link,
tier, estimated, workload, harness, every parameter but the grouped ones) and in their variant label
once the grouped parameters' tokens (``-seed0``) are taken out of it. Only numbers are
aggregated; a metric some members lack is aggregated over the members that have it, and
its own count says how many. Nothing is written: the groups are a view of the records,
their ids listed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

Row = dict[str, Any]

AGGREGATES = ("mean", "min", "max")
# ``estimated`` too: an estimate and a measurement of one point are never one mean or range
KEY_FIELDS = ("unit", "role", "link", "tier", "estimated", "workload", "harness")


def _strip_label(variant: str, by: list[str]) -> str:
    """``variant`` without the tokens of the grouped parameters (``-seed0``,
    ``seed=1``)."""
    out = variant or ""
    for k in by:
        out = re.sub(rf"(^|[-_,; ]){re.escape(k)}[=_]?[^-_,; ]*", "", out, flags=re.I)
    return out.strip("-_,; ")


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return float(v)


def group(rows: Iterable[Row], by: list[str], agg: Iterable[str] = AGGREGATES
          ) -> list[Row]:
    """Records grouped over the parameters ``by`` (see the module docstring), in the
    order of each group's first record. Each group: the key fields, ``variant``,
    ``params`` (without ``by``), ``n``, ``by`` -> the values seen, ``ids`` and
    ``metrics`` -> ``{name: {"unit", "n", <agg>: value}}``."""
    agg = [a for a in agg]
    bad = [a for a in agg if a not in AGGREGATES]
    if bad:
        raise ValueError(f"--agg takes {', '.join(AGGREGATES)}, not {', '.join(bad)}")
    groups: dict[str, list[Row]] = {}
    for r in rows:
        params = {k: v for k, v in (r.get("params") or {}).items() if k not in by}
        key = json.dumps([[r.get(f) for f in KEY_FIELDS],
                          _strip_label(str(r.get("variant") or ""), by), params],
                         sort_keys=True, default=str)
        groups.setdefault(key, []).append(r)
    out: list[Row] = []
    for members in groups.values():
        first = members[0]
        g: Row = {f: first.get(f) for f in KEY_FIELDS}
        g["variant"] = _strip_label(str(first.get("variant") or ""), by)
        g["params"] = {k: v for k, v in (first.get("params") or {}).items() if k not in by}
        g["n"] = len(members)
        for k in by:
            vals = [m.get("params", {}).get(k) for m in members if k in m.get("params", {})]
            # distinct by printed form: a value may be a table or a list (unhashable)
            g[k] = sorted({json.dumps(v, sort_keys=True, default=str): v for v in vals}.values(),
                          key=str)
        g["ids"] = [m["id"] for m in members if "id" in m]
        metrics: dict[str, dict[str, Any]] = {}
        names = list(dict.fromkeys(n for m in members for n in m.get("metrics", {})))
        for name in names:
            vals = [x for m in members if name in m.get("metrics", {})
                    if (x := _number(m["metrics"][name].get("value"))) is not None]
            if not vals:
                continue
            entry: dict[str, Any] = {"unit": next(m["metrics"][name].get("unit", "")
                                                  for m in members
                                                  if name in m.get("metrics", {})),
                                     "n": len(vals)}
            for a in agg:
                entry[a] = (sum(vals) / len(vals) if a == "mean" else min(vals) if a == "min"
                            else max(vals))
            metrics[name] = entry
        g["metrics"] = metrics
        out.append(g)
    return out


def columns(groups: list[Row], by: list[str], agg: list[str],
            wanted: list[str] | None = None) -> list[str]:
    """Columns of the grouped table: the point, ``n``, the grouped values, then each
    metric (all, or ``wanted``) once per aggregate (``ppl mean``). A wanted name that is
    not a metric of any group is kept as it is (a field or parameter)."""
    metrics = list(dict.fromkeys(m for g in groups for m in g["metrics"]))
    head = ["unit", "variant", "role", "tier", "params", "n", *by]
    if wanted:
        head = []
        for w in wanted:
            if w in metrics:
                head += [f"{w} {a}" for a in agg]
            else:
                head.append(w)
        return head
    return head + [f"{m} {a}" for m in metrics for a in agg]


def lookup(g: Row, column: str) -> Any:
    """The value of a grouped-table column (``ppl mean``, ``n``, a field or parameter)."""
    name, _, a = column.rpartition(" ")
    if name and a in AGGREGATES:
        return (g["metrics"].get(name) or {}).get(a)
    if column in g:
        return g[column]
    return (g.get("params") or {}).get(column)
