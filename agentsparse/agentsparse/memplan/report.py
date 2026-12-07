"""Text of ``asp memplan``: one table row per sweep point, or the whole picture of one."""

from __future__ import annotations

from typing import Any


def _mb(b: float) -> str:
    return f"{b / 1e6:,.1f}"


def _gb(b: float) -> str:
    return f"{b / 1e9:,.2f}"


def _runs(rows: list[dict[str, Any]], step: str, same: tuple[str, ...]
          ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Consecutive rows equal in ``same`` whose ``step`` memory index rises by one, as
    (first, last): a 24-way shard prints as one line."""
    out: list[list[dict[str, Any]]] = []
    for row in rows:
        prev = out[-1][-1] if out else None
        if (prev is not None and all(prev[k] == row[k] for k in same)
                and _index(row[step]) == _index(prev[step]) + 1
                and row[step].split("[")[0] == prev[step].split("[")[0]):
            out[-1].append(row)
        else:
            out.append([row])
    return [(g[0], g[-1]) for g in out]


def _index(name: str) -> int:
    return int(name.split("[")[1].rstrip("]")) if "[" in name else -1


def _span(first: dict[str, Any], last: dict[str, Any], key: str) -> str:
    a, b = first[key], last[key]
    a, b = (",".join(a), ",".join(b)) if isinstance(a, list) else (str(a), str(b))
    return a if first is last else f"{a}..{b}"


def table(title: str, results: list[dict[str, Any]]) -> str:
    axes = list(results[0]["values"]) if results else []
    phases = list(dict.fromkeys(p["phase"] for r in results for p in r.get("phases", [])))
    kinds = list(dict.fromkeys(k for r in results for k in r.get("read_per_token_by_kind", {})))
    head = [*axes, "fits", *(f"{k} GB" for k in kinds), *(f"{k} MB/tok" for k in kinds),
            *(f"{p} ms" for p in phases), "tok/s", "binding"]
    rows = []
    for r in results:
        row = [str(r["values"][a]) for a in axes]
        if not r["ok"]:
            rows.append([*row, "REFUSED", *[""] * (len(head) - len(row) - 2),
                         r["refusals"][0][:90]])
            continue
        cap = r["capacity"]["kinds"]
        ph = {p["phase"]: p for p in r["phases"]}
        row += ["yes", *(_gb(cap[k]["used"]) for k in kinds),
                *(_mb(r["read_per_token_by_kind"].get(k, 0)) for k in kinds),
                *(f"{ph[p]['seconds'] * 1e3:.2f}" if p in ph else "-" for p in phases),
                _tok_s(r), _short(r)]
        rows.append(row)
    widths = [max(len(h), *(len(x[i]) for x in rows)) for i, h in enumerate(head)]
    widths[-1] = len(head[-1])
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [f"{title}: {len(results)} point(s)", fmt.format(*head)]
    lines += [fmt.format(*row) for row in rows]
    return "\n".join(lines)


def _short(r: dict[str, Any]) -> str:
    worst = max(r["phases"], key=lambda p: p["seconds"])
    return f"{worst['phase']}: {worst['binding']['what']}"


def detail(title: str, r: dict[str, Any]) -> str:
    vals = " ".join(f"{k}={v}" for k, v in r["values"].items())
    out = [f"{title}{' at ' + vals if vals else ''} on {r['card']}"]
    if r["refusals"]:
        out.append("REFUSED: does not fit")
        out += [f"  - {x}" for x in r["refusals"]]
    out.append("capacity")
    for kind, c in r["capacity"]["kinds"].items():
        if c["memories_used"]:
            out.append(f"  {kind:<6} {_gb(c['used']):>8} of {_gb(c['capacity'])} GB, "
                       f"{c['memories_used']} memories used")
    groups: dict[tuple, int] = {}
    for m in r["masters"]:
        key = (m["unit"], m["memory"].split("[")[0], m["width"], m["clock_mhz"])
        groups[key] = groups.get(key, 0) + 1
    out.append("masters: " + "; ".join(f"{n} x {w}-bit at {c:g} MHz on {kind} ({unit})"
                                       for (unit, kind, w, c), n in groups.items()))
    out.append("memories used (MB used of capacity, masters, residents)")
    for first, last in _runs(r["capacity"]["memories"], "memory",
                                ("slr", "used", "capacity", "residents")):
        out.append(f"  {_span(first, last, 'memory'):<20} {first['slr']:<5} "
                   f"{_mb(first['used']):>9} of {_mb(first['capacity'])}  "
                   f"{_span(first, last, 'masters')}  {','.join(first['residents'])}")
    out.append("placement (resident shards -> memory, base offset, MB each, master; the "
               "offsets are advisory: no tool applies them, docs/memplan.md section 3)")
    for first, last in _runs(r["regions"], "memory", ("resident", "base", "bytes")):
        out.append(f"  {first['resident']:<12} {_span(first, last, 'shard'):>6} -> "
                   f"{_span(first, last, 'memory'):<20} +{first['base']:#011x} "
                   f"{_mb(first['bytes']):>9}  {_span(first, last, 'master')}")
    for w in r["warnings"]:
        out.append(f"warning: {w}")
    if not r["ok"]:
        return "\n".join(out)
    out.append("bytes read a token (MB): " + ", ".join(
        f"{k} {_mb(v)}" for k, v in r["read_per_token_by_kind"].items()))
    out.append("phases (one after another; each its longest term)")
    for p in r["phases"]:
        b = p["binding"]
        out.append(f"  {p['phase']:<10} {p['seconds'] * 1e3:8.3f} ms  {b['what']}, "
                   f"{b['detail']}")
    out.append(f"ceiling {_tok_s(r)} tokens/s; binding: {r['binding']}" if r["tok_s"]
               is not None else "ceiling: none (nothing in the plan reads or computes a "
               "token: every read and cycles_per_token is 0)")
    out.append("assumptions")
    out += [f"  - {a}" for a in r["assumptions"]]
    if r["inputs"]:
        out.append("inputs (plan [source])")
        out += [f"  {k}: {v['kind']}: {v['source']}" for k, v in r["inputs"].items()]
    return "\n".join(out)


def _tok_s(r: dict) -> str:
    return "-" if r["tok_s"] is None else f"{r['tok_s']:.1f}"
