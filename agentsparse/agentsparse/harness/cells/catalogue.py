"""The cell catalogue: every library cell at its catalogue points, with its error metrics
(exhaustive, :func:`agentsparse.harness.cells.characterize`) and its FPGA cost between
registers, read from records.

Costs are never computed here: they come from the ``cost`` records that ``asp replay run
--scope cell --through synth`` writes (Vivado out of context, the cell between an input
and an output register; tier ``synth_fpga``, ``params.SCOPE = "cell"``). A cell point with
no such record shows ``-``, so a table never mixes measured and missing numbers silently.
:data:`POINTS` lists the parameter points the catalogue shows besides each cell's default,
and :func:`grid_args` the ``asp replay run`` arguments that measure exactly those points.

``asp replay cells --errors [--records FILE] [--markdown]`` prints the table.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from . import Cell, characterize, load, names

# Parameter points shown besides each cell's default (sidecar [params]).
POINTS: dict[str, list[dict[str, int]]] = {
    "add_trunc": [{"K": 2}, {"K": 6}],
    "add_seg": [{"S": 2}],
    "mul_bam": [{"V": 6, "H": 0}, {"V": 8, "H": 2}],
    "mul_cmp42": [{"K": 4}, {"K": 8}],
}
COST_TIER = "synth_fpga"
COST_METRICS = ("lut", "ff", "carry8", "dsp", "wns_ns", "logic_levels")
ERROR_METRICS = ("error_rate", "med", "mred", "wce", "bias", "mag_bias",
                 "zero_exact_errors")


def entries(points: Mapping[str, list[dict[str, int]]] | None = None) -> list[Cell]:
    """Every library cell at its default point, then at its extra catalogue points."""
    pts = POINTS if points is None else points
    out: list[Cell] = []
    for name in names():
        c = load(name)
        out.append(c)
        for p in pts.get(name, []):
            b = c.bind(p)
            if b.point != c.point:
                out.append(b)
    return out


def grid_args(op: str) -> list[str]:
    """``--cell ... --grid ...`` for ``asp replay run`` covering the catalogue points of
    the cells of ``op`` (the grid's cross product binds each cell to its own names only;
    duplicates are dropped by the run)."""
    cs = [n for n in names() if load(n).op == op]
    axes: dict[str, set[int]] = {}
    for n in cs:
        for p in [load(n).point, *POINTS.get(n, [])]:
            for k, v in p.items():
                axes.setdefault(k, set()).add(int(v))
    out = ["--cell", *cs]
    for k in sorted(axes):
        out += ["--grid", f"{k}=" + ",".join(str(v) for v in sorted(axes[k]))]
    return out


def _value(metric: Any) -> Any:
    return metric.get("value") if isinstance(metric, dict) else metric


def costs(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(cell name, point JSON): metrics}`` of the latest successful cell-scope Vivado
    synthesis record of each cell point (metric values without units, plus ``clk_mhz``)."""
    out: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    for r in records:
        p = r.get("params") or {}
        if (r.get("link") != "cost" or r.get("tier") != COST_TIER or not r.get("ok")
                or p.get("SCOPE") != "cell"):
            continue
        name = str(r.get("unit"))
        try:
            c = load(name)
        except Exception:  # a study's own cell: not part of the library catalogue
            continue
        point = {k: p[k] for k in c.tunable if k in p}
        key = (name, json.dumps({**c.point, **point}, sort_keys=True))
        vals = {k: _value(v) for k, v in (r.get("metrics") or {}).items()}
        vals["clk_mhz"] = p.get("clk_mhz")
        ts = str(r.get("ts", ""))
        if key not in out or ts >= out[key][0]:
            out[key] = (ts, vals)
    return {k: v for k, (_, v) in out.items()}


def rows(records: Iterable[Mapping[str, Any]] | None = None,
         points: Mapping[str, list[dict[str, int]]] | None = None) -> list[dict[str, Any]]:
    """One row per catalogue entry: identity, error metrics and (when recorded) cost."""
    cost = costs(records or [])
    out = []
    for c in entries(points):
        ch = characterize(c)
        row: dict[str, Any] = {
            "cell": c.name, "label": c.label, "class": c.cls, "op": c.op,
            "widths": f"{c.w_a}x{c.w_b}->{c.w_y}", "latency": c.latency,
            "params": dict(c.point), "exhaustive": ch["exhaustive"],
            **{k: ch[k] for k in ERROR_METRICS},
        }
        found = cost.get((c.name, json.dumps(c.point, sort_keys=True)))
        row["cost"] = {k: found.get(k) for k in (*COST_METRICS, "clk_mhz")} if found else None
        out.append(row)
    return out


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


HEADER = ("cell", "class", "op", "params", "error rate", "MED", "MRED", "WCE", "bias",
          "mag bias", "0-errs", "LUT", "FF", "CARRY8", "WNS ns")
# Without cost columns (``asp replay cells --errors``): identity and error metrics only.
ERROR_HEADER = HEADER[:11]


def table(rs: list[dict[str, Any]], *, markdown: bool = False, cost: bool = True) -> str:
    """The catalogue as text (aligned columns) or as a Markdown table; ``cost=False``
    leaves out the cost columns (error metrics only)."""
    header = HEADER if cost else ERROR_HEADER
    body = []
    for r in rs:
        c = r["cost"] or {}
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items()) or "-"
        row = (r["cell"], r["class"], r["op"], params, _fmt(r["error_rate"]),
               _fmt(r["med"]), _fmt(r["mred"]), _fmt(r["wce"]), _fmt(r["bias"]),
               _fmt(r["mag_bias"]), _fmt(r["zero_exact_errors"]), _fmt(c.get("lut")),
               _fmt(c.get("ff")), _fmt(c.get("carry8")), _fmt(c.get("wns_ns"), 3))
        body.append(row[:len(header)])
    if markdown:
        lines = ["| " + " | ".join(header) + " |",
                 "|" + "|".join("---" if i < 4 else "---:" for i in range(len(header))) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in body]
        return "\n".join(lines)
    widths = [max(len(h), *(len(row[i]) for row in body)) for i, h in enumerate(header)]
    fmt = "  ".join(f"{{:<{w}}}" if i < 4 else f"{{:>{w}}}" for i, w in enumerate(widths))
    return "\n".join(fmt.format(*row) for row in [header, *body])


CATALOGUE_RECORDS = Path(__file__).with_name("catalogue.jsonl")


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Records of a JSONL file or a study directory (``agentsparse.results.load``)."""
    from agentsparse import results

    return results.load(path)
