"""Power records are compared only like with like: ``asp asic pairs``.

A power number depends on the corner, the clock, where the activity came from and which
vectors drove it, so a candidate/baseline pair is only formed when all four match. The
records already carry them where ``results.vs_baseline`` keys its pairs: ``params``
holds ``corner`` and ``clk_mhz``; ``workload`` is ``default-activity`` or
``<source>:<vector set>`` (source ``rtl`` or ``gate``, the vector set as ``--workload``
named it, else ``tb/<top>`` or ``file:<dump>``). So mismatched records never pair.

This module says *why* a power record did not pair: for each candidate without a
baseline, the nearest baseline record of the same study, harness and tier, and the
fields in which they differ. It also warns when a pair's two sides were driven by
different port stimulus under the same vector-set name (the digest in the note): expected
for a reactive testbench whose memory model answers the unit's own requests, not for a
replayed capture.
"""

from __future__ import annotations

import re
from typing import Any

from .. import results

POWER_METRICS = ("power_dyn_w", "power_total_w", "power_leak_w")
KEY_PARAMS = ("corner", "clk_mhz")


def _source(workload: str | None) -> tuple[str, str]:
    w = workload or ""
    if w == "default-activity":
        return "default", ""
    if ":" in w:
        head, rest = w.split(":", 1)
        if head in ("rtl", "gate"):
            return head, rest
    raise ValueError(f"power record has invalid activity workload {workload!r}; a file "
                     "written before the 1.0 contracts needs "
                     f"`python {results.conventions.MIGRATION_SCRIPT} STUDY_DIR` once")


def differences(cand: dict[str, Any], base: dict[str, Any]) -> list[str]:
    """What keeps two power records from pairing, in plain words."""
    out = []
    cp, bp = cand.get("params", {}), base.get("params", {})
    for k in KEY_PARAMS:
        if cp.get(k) != bp.get(k):
            out.append(f"{k} {cp.get(k)} vs {bp.get(k)}")
    cs, cv = _source(cand.get("workload"))
    bs, bv = _source(base.get("workload"))
    if cs != bs:
        out.append(f"activity source {cs} vs {bs}")
    if cv != bv:
        out.append(f"vector set {cv or '-'} vs {bv or '-'}")
    other = sorted(k for k in set(cp) | set(bp) if k not in KEY_PARAMS and cp.get(k) != bp.get(k))
    if other:
        out.append("params " + ", ".join(f"{k}={cp.get(k)} vs {bp.get(k)}" for k in other))
    return out


def _digest(rec: dict[str, Any]) -> str | None:
    m = re.search(r"stimulus digest ([0-9a-f]{12})", rec.get("note", ""))
    return m.group(1) if m else None


def power_pairs(rows: list[dict[str, Any]], metric: str = "power_dyn_w",
                tier: str = "route_asic") -> list[dict[str, Any]]:
    """``vs_baseline`` over the power records, each row with ``why_not`` (no baseline:
    the nearest baseline and what differs) or ``warning`` (paired, stimulus differs)."""
    by_id = {r["id"]: r for r in rows}
    usable = [r for r in results.select(rows, tier=tier)
              if results.value(r, metric) is not None]
    bases = [r for r in usable if r["role"] == "baseline"]
    out = []
    for row in results.vs_baseline(rows, metric, tier=tier):
        cand = by_id[row["candidate_id"]]
        row = {**row, "corner": cand["params"].get("corner"),
               "clk_mhz": cand["params"].get("clk_mhz")}
        if row["baseline"] is None:
            near = [b for b in bases if b["study"] == cand["study"]
                    and b["harness"] == cand["harness"]]
            if not near:
                row["why_not"] = "no baseline power record in this study and harness"
            else:
                diffs = sorted((differences(cand, b), b["id"]) for b in near)
                best, bid = min(diffs, key=lambda d: len(d[0]))
                row["why_not"] = (f"nearest baseline {bid} differs in: " + "; ".join(best)
                                  if best else f"baseline {bid} is not ok")
        else:
            cd, bd = _digest(cand), _digest(by_id[row["baseline_id"]])
            if cd and bd and cd != bd:
                row["warning"] = (f"same vector-set name, different port stimulus ({cd} vs "
                                  f"{bd}): fine for a reactive testbench, not for a replayed "
                                  "capture")
        out.append(row)
    return out


def cli(args: Any) -> int:
    from .. import study as study_mod

    try:
        where = args.records or study_mod.load().root
    except study_mod.StudyError as exc:
        print(f"asp asic pairs: {exc} (or pass --records FILE)")
        return 2
    rows = results.load(where)
    try:
        results.conventions.require_migrated(results.active(rows), where)
    except results.conventions.UnmigratedRecords as exc:
        print(f"asp asic pairs: {exc}")
        return 2
    pairs = power_pairs(rows, args.metric)
    if args.json:
        import json

        print(json.dumps(pairs, indent=2, default=str))
        return 0
    if not pairs:
        print(f"asp asic pairs: no candidate route_asic record carries {args.metric}")
        return 0
    for p in pairs:
        head = (f"{p['unit']} {p.get('variant') or ''} {p['corner']} @ {p['clk_mhz']} MHz "
                f"[{p['workload']}]")
        if p["baseline"] is None:
            print(f"{head}: {p['candidate']:.4g} W, NOT PAIRED: {p['why_not']}")
        else:
            print(f"{head}: {p['candidate']:.4g} W vs baseline {p['baseline']:.4g} W "
                  f"(x{p['ratio']:.3f})" + (f"  WARNING {p['warning']}" if "warning" in p
                                            else ""))
    return 0


__all__ = ["differences", "power_pairs"]
