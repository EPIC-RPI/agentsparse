"""Fit and check the memory model's locality and bank terms against the card records.

Replays the golden request list of every ``fpga`` sink-mode record of the locality sweep
in a records file (unit and paired baseline runs; the later bank sweep is ``bank_fit.py``'s)
through :class:`agentsparse.hwtools.sim.AxiReadMemory` from a plain-Python master (issue
whenever AR-ready, always R-ready, one ID: the units' tag 0) and compares the port
efficiency with the card's. Without the terms the master reproduces the harness's
``sim_rtl`` records within 0.1 % (0.7077 / 0.1842 / 0.9987 against 0.7080 / 0.1839 /
0.9986 for scattered 4-, 1- and 16-beat blocks), so it stands in for the cocotb simulation
and runs in about a minute.

    python -m agentsparse.harness.memory_path.example.locality_fit           # fit + report
    python -m agentsparse.harness.memory_path.example.locality_fit --preset hbm_u280

The fit (``--fit``) is a grid search of the two constants of ``hbm_u280_banks``
(``row_hit_saving``, ``bank_cycle``) on the stated fit points only, everything else held
out; ``--preset`` just evaluates a named preset. Throttled and drain runs are excluded
(the consumer and the write-back, not the read memory, set their speed).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config
from agentsparse.hwtools.sim import AxiReadMemory

HERE = Path(__file__).resolve().parent
NOT_KNOBS = ("mode", "BEAT_W", "MAX_BURST")
# Fit points: one per constant. stride 2 (256 B apart, 4-beat) sets the locality saving;
# stride 128 (16 KiB apart: one bank, a new row every request) sets the bank cycle.
FIT = ({"pattern": "strided", "stride": 2, "block_beats": 4},
       {"pattern": "strided", "stride": 128, "block_beats": 4})


def traffic_class(knobs: dict[str, Any], role: str) -> str:
    """The class a point is reported under."""
    pat, bb = knobs.get("pattern"), knobs.get("block_beats", 4)
    if "beats" in knobs and pat is None:
        return "sequential pass-through"
    if role == "baseline":
        return "baseline (pass-through, 16-beat)"
    if pat == "contiguous":
        return f"contiguous {bb}-beat" + ("" if knobs.get("coalesce", True) else ", uncoalesced")
    if pat == "runs":
        return "runs, " + ("coalesced" if knobs.get("coalesce", True) else "uncoalesced")
    if pat == "strided":
        gap = int(knobs.get("stride", 2)) * bb * 32
        return f"strided {bb}-beat, {_size(gap)} apart"
    if pat == "list":
        return f"window shuffle {_size(int(knobs.get('seed', 0)))}"
    if pat == "scattered":
        span = knobs.get("span")
        return f"scattered {bb}-beat" + (f", span {_size(int(span) * bb * 32)}" if span else "")
    return str(pat)


def _size(n: int) -> str:
    return f"{n // 1024} KiB" if n >= 1024 else f"{n} B"


def list_indices(points_files: list[Path]) -> dict[int, list[int]]:
    """Explicit index lists of ``indices`` points by seed (a record keeps only
    ``pattern: list`` and the seed, so the list is looked up in the points file)."""
    out: dict[int, list[int]] = {}
    for f in points_files:
        for spec in json.loads(f.read_text()):
            pt = spec.get("point", {})
            if "indices" in pt:
                out[int(pt.get("seed", 0))] = [int(i) for i in pt["indices"]]
    return out


def card_points(records: Path, lists: dict[int, list[int]]) -> list[dict[str, Any]]:
    """Every fpga sink-mode run of the locality sweep (latest per unit, role and params):
    knobs, unit, role and the card's port efficiency. The later bank sweep's runs (they
    carry ``OUT_BEATS``: interleaved regions, ``mp_zip2``, ``mp_dup``, wider consumers) are
    left to ``bank_fit.py``, whose masters and job builders they need."""
    latest: dict[str, dict[str, Any]] = {}
    for line in records.read_text().splitlines():
        r = json.loads(line)
        prm = r.get("params", {})
        if (r["tier"] != "fpga" or prm.get("mode") != "sink" or "OUT_BEATS" in prm
                or "port_efficiency" not in r["metrics"]):
            continue
        knobs = {k: v for k, v in prm.items() if k not in NOT_KNOBS}
        if knobs.get("pattern") == "list":
            if int(knobs.get("seed", 0)) not in lists:
                continue
            knobs = {**knobs, "indices": lists[int(knobs["seed"])]}
        key = json.dumps([r["unit"], r["role"], {k: v for k, v in knobs.items()
                                                 if k != "indices"}], sort_keys=True)
        latest[key] = {"unit": r["unit"], "role": r["role"], "knobs": knobs,
                       "card": r["metrics"]["port_efficiency"]["value"]}
    return list(latest.values())


def requests_of(pt: dict[str, Any], p: dict[str, Any]) -> list[tuple[int, int]]:
    return list(_job(pt, p).requests or [])


def replay(requests: list[tuple[int, int]], model: AxiReadMemory,
           max_cycles: int = 20_000_000) -> float:
    """Port efficiency (beats over first AR to last beat) of ``requests`` on ``model``."""
    i, first = 0, None
    for _ in range(max_cycles):
        out = model.begin_cycle()
        arvalid = i < len(requests)
        addr, beats = requests[i] if arvalid else (0, 1)
        if arvalid and first is None:
            first = model.cycle
        model.end_cycle(arvalid, 0, addr, beats - 1, True)
        if arvalid and out["arready"]:
            i += 1
        if i == len(requests) and not any(model.queues.values()):
            break
    return len(model.r_beat_cycles) / (model.r_beat_cycles[-1] - (first or 0) + 1)


def predict(reqs: list[tuple[int, int]], p: dict[str, Any], preset: str,
            **over: Any) -> float:
    mem = {a: b"" for off, n in reqs
           for a in range(off, off + p["BEAT_BYTES"] * n, p["BEAT_BYTES"])}
    model = AxiReadMemory.preset(preset, mem, n_ids=1 << p["TAG_W"], seed=1, **over)
    return replay(reqs, model)


# Pricing fit points: scattered 4-beat (seed 1) sets the round trip, stride 2 the saving.
PRICING_FIT = ({"pattern": "scattered", "block_beats": 4, "seed": 1},
               {"pattern": "strided", "stride": 2, "block_beats": 4})


def price(pt: dict[str, Any], p: dict[str, Any], profile: str, **over: Any) -> float | None:
    from agentsparse.estimators import hbm_pricing

    from ..model.estimate import estimate

    job = _job(pt, p)
    saved = dict(hbm_pricing.PROFILES[profile])
    hbm_pricing.PROFILES[profile].update(over)
    try:
        est = estimate(job, p, "sink", profile=profile)
    finally:
        hbm_pricing.PROFILES[profile].clear()
        hbm_pricing.PROFILES[profile].update(saved)
    return None if est is None else est["port_efficiency"]


def _job(pt: dict[str, Any], p: dict[str, Any]) -> Any:
    knobs = pt["knobs"]
    if "beats" in knobs and "pattern" not in knobs:
        return protocol.build_job("mp_passthrough", knobs, p)
    job = protocol.build_job("mp_index_gather", knobs, p)
    return protocol.baseline_job(job, p) if pt["role"] == "baseline" else job


def is_pricing_fit(pt: dict[str, Any]) -> bool:
    return pt["role"] == "candidate" and any(
        all(pt["knobs"].get(k) == v for k, v in f.items()) for f in PRICING_FIT)


def is_fit(pt: dict[str, Any]) -> bool:
    return pt["role"] == "candidate" and any(
        all(pt["knobs"].get(k) == v for k, v in f.items()) for f in FIT)


def report(points: list[dict[str, Any]], preds: dict[int, float], label: str,
           fit_rule: Any = None) -> None:
    fit_rule = fit_rule or is_fit
    print(f"\n== {label}: model / card port efficiency")
    by_class: dict[str, list[float]] = {}
    for k, pt in enumerate(points):
        ratio = preds[k] / pt["card"]
        cls = traffic_class(pt["knobs"], pt["role"])
        by_class.setdefault(cls, []).append(ratio)
        tag = "fit " if fit_rule(pt) else "held"
        print(f"  {tag} {ratio:.3f}  model {preds[k]:.3f} card {pt['card']:.3f}  {cls}")
    print("  per class (geometric mean of model / card):")
    for cls in sorted(by_class):
        r = by_class[cls]
        g = math.exp(sum(math.log(x) for x in r) / len(r))
        print(f"    {g:.3f}  (n={len(r)})  {cls}")
    held = [preds[k] / pt["card"] for k, pt in enumerate(points) if not fit_rule(pt)]
    worst = max(held, key=lambda x: abs(math.log(x)))
    print(f"  held out: n={len(held)}, mean |error| "
          f"{sum(abs(x - 1) for x in held) / len(held):.3f}, worst {worst:.3f}")


def fidelity_by_class(records: Path, low: str, memory: str | None) -> int:
    """``results.fidelity`` of port efficiency, ``low`` tier over ``fpga``, per traffic
    class (drain and throttled runs listed separately), for the low-tier records of one
    memory preset (``params.memory``; default: the harness default). ``results.fidelity``
    pairs them with the card's, which carry no preset (results.md, "Points and pairing")."""
    from agentsparse import results

    from ..records import DEFAULT_MEMORY

    memory = memory or DEFAULT_MEMORY
    rows = [r for r in results.load(records) if not r.get("variant") and (
        r["tier"] == "fpga" or r.get("params", {}).get("memory") == memory)]
    pairs = results.fidelity(rows, "port_efficiency", low, "fpga")
    by_class: dict[str, list[float]] = {}
    for pr in pairs:
        prm = pr["params"]
        knobs = {k: v for k, v in prm.items() if k not in (*NOT_KNOBS, "memory")}
        role = next(r["role"] for r in rows if r["id"] == pr["low_id"])
        cls = traffic_class(knobs, role)
        if prm.get("mode") != "sink":
            cls = f"{prm.get('mode')}: {cls}"
        by_class.setdefault(cls, []).append(pr["ratio"])
    print(f"== {low} / fpga port_efficiency, memory {memory}")
    for cls in sorted(by_class):
        r = by_class[cls]
        g = math.exp(sum(math.log(x) for x in r) / len(r))
        print(f"  {g:.3f}  (n={len(r)}, {min(r):.3f}..{max(r):.3f})  {cls}")
    sink = [x for c, v in by_class.items() if ":" not in c for x in v]
    if sink:
        g = math.exp(sum(math.log(x) for x in sink) / len(sink))
        print(f"  sink overall: n={len(sink)}, geomean {g:.3f}, {min(sink):.3f}..{max(sink):.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", default=str(HERE / "results" / "records.jsonl"))
    ap.add_argument("--points", action="append", default=[str(HERE / "points_locality.json")],
                    help="points files holding the index lists of 'indices' points")
    ap.add_argument("--preset", help="only evaluate this AxiReadMemory preset")
    ap.add_argument("--pricing", metavar="PROFILE",
                    help="evaluate an hbm_pricing profile instead (with 'fit': fit "
                    "axi3_hbm_pc_256_banks's latency_cycles and row_hit_saving)")
    ap.add_argument("--savings", default="0:41:2", help="row_hit_saving grid start:stop:step")
    ap.add_argument("--cycles", default="12:21:1", help="bank_cycle grid start:stop:step")
    ap.add_argument("--fidelity", metavar="LOW_TIER",
                    help="print results.fidelity (LOW_TIER / fpga) per traffic class")
    ap.add_argument("--memory", help="with --fidelity: the low-tier records of this memory "
                    "preset (params.memory; default: the harness default)")
    args = ap.parse_args(argv)
    if args.fidelity:
        return fidelity_by_class(Path(args.records), args.fidelity, args.memory)
    p = config.params()
    points = card_points(Path(args.records), list_indices([Path(f) for f in args.points]))
    if args.pricing:
        prof = "axi3_hbm_pc_256_banks" if args.pricing == "fit" else args.pricing
        over: dict[str, float] = {}
        if args.pricing == "fit":
            fit = [pt for pt in points if is_pricing_fit(pt)]
            best: tuple[float, float, float] | None = None
            for lat10 in range(850, 1101, 2):
                for sav2 in range(0, 81):
                    o = {"latency_cycles": lat10 / 10, "row_hit_saving": sav2 / 2}
                    err = sum(abs((price(pt, p, prof, **o) or 0) / pt["card"] - 1)
                              for pt in fit)
                    if best is None or err < best[0]:
                        best = (err, o["latency_cycles"], o["row_hit_saving"])
            assert best is not None
            over = {"latency_cycles": best[1], "row_hit_saving": best[2]}
            print(f"pricing fit on {[pt['knobs'] for pt in fit]}: {over}")
        preds = {k: price(pt, p, prof, **over) for k, pt in enumerate(points)}
        keep = [k for k, v in preds.items() if v is not None]
        report([points[k] for k in keep], {i: preds[k] for i, k in enumerate(keep)},
               f"pricing {prof} {over or ''}", is_pricing_fit)
        return 0
    reqs = [requests_of(pt, p) for pt in points]
    if args.preset:
        report(points, {k: predict(r, p, args.preset) for k, r in enumerate(reqs)},
               args.preset)
        return 0
    fit = [k for k, pt in enumerate(points) if is_fit(pt)]
    best: tuple[float, int, int] | None = None
    for s in range(*map(int, args.savings.split(":"))):
        for c in range(*map(int, args.cycles.split(":"))):
            err = sum(abs(predict(reqs[k], p, "hbm_u280_banks", row_hit_saving=s,
                                  bank_cycle=c) / points[k]["card"] - 1) for k in fit)
            if best is None or err < best[0]:
                best = (err, s, c)
    assert best is not None
    _, s, c = best
    print(f"fit on {[points[k]['knobs'] for k in fit]}: row_hit_saving {s}, bank_cycle {c} "
          f"(mean |error| on the fit points {best[0] / len(fit):.4f})")
    report(points, {k: predict(r, p, "hbm_u280_banks", row_hit_saving=s, bank_cycle=c)
                    for k, r in enumerate(reqs)}, f"hbm_u280_banks fitted ({s}, {c})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
