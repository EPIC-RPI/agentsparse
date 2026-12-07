"""Fit and check the memory model's multi-stream bank terms against the card records.

The sweep is ``points_banks_card.json`` (job builder ``bank_jobs.py``). Its fit / held-out
split was fixed in this file before the card ran (``FIT``, unchanged since); every other
card sink point, new and earlier, is held out.

    python -m agentsparse.harness.memory_path.example.bank_fit            # fast check
    python -m agentsparse.harness.memory_path.example.bank_fit --fit      # refit row_open
    python -m agentsparse.harness.memory_path.example.bank_fit --records  # sim_rtl / card
    python -m agentsparse.harness.memory_path.example.bank_fit --pricing  # model / card

The fast check replays every card sink point's golden requests through each memory preset
from a plain-Python master of its unit (``replay_list`` for the index gather and the
pass-through, ``replay_zip`` for ``mp_zip2``; within 0.1 % / 2 % of the cocotb runs) and
prints model / card per point and the held-out mean |error| per preset. ``--records``
does the same from the ``sim_rtl`` records (the authoritative numbers). ``--table``
prints the sweep in cycles per request, the form the mechanism is read in.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "results" / "records.jsonl"
JOB_REF = "agentsparse.harness.memory_path.example.bank_jobs::job"
PRESETS = ("hbm_u280", "hbm_u280_banks", "hbm_u280_banks2")
NOT_KNOBS = ("mode", "BEAT_W", "MAX_BURST")
# the earlier fit points of hbm_u280_banks (locality_fit.FIT, first bitstream): not held out
EARLIER_FIT = ({"pattern": "strided", "stride": 2, "block_beats": 4},
               {"pattern": "strided", "stride": 128, "block_beats": 4})

# Declared before the card run. A model term may be fitted on these points only.
#  - one bank, a new row on every request (16 KiB stride), 8- and 16-beat requests: how
#    long a bank stays busy after a re-open, as a function of the request length;
#  - mp_zip2, 2 streams, regions 1 MiB apart (on the bank period): the only multi-ID
#    point a cross-ID term (a controller reorder window) may be fitted on;
#  - mp_zip2, 2 streams off the bank period, credit 32 (earlier sweep, card 0.656): the
#    point a lightly-loaded latency term may be fitted on, if one is added.
FIT: tuple[tuple[str, dict[str, Any]], ...] = (
    ("mp_index_gather", {"pattern": "strided", "block_beats": 8, "stride": 64, "n": 2048}),
    ("mp_index_gather", {"pattern": "strided", "block_beats": 16, "stride": 32, "n": 2048}),
    ("mp_zip2", {"streams": 2, "stride_pages": 256, "credit": 0, "beats": 16384}),
    ("mp_zip2", {"streams": 2, "stride_pages": 257, "credit": 32, "beats": 16384}),
)


def is_fit(unit: str, role: str, knobs: dict[str, Any]) -> bool:
    """Whether a card point is one of the declared fit points (candidates only)."""
    return role == "candidate" and any(
        unit == u and all(knobs.get(k) == v for k, v in f.items()) for u, f in FIT)


# ── a plain-Python master for each unit (stands in for the RTL simulation) ──────────────


def replay_list(requests: list[tuple[int, int]], model: Any, max_cycles: int = 20_000_000
                ) -> dict[str, float]:
    """One ID, requests in list order, issued whenever AR-ready (``mp_index_gather``,
    ``mp_passthrough``): port efficiency over first AR to last beat, and the mean time a
    request is outstanding (Little's law, as the wrapper's counters give it)."""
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
    return _summary(model, first or 0)


def replay_zip(tag_requests: dict[int, list[tuple[int, int]]], limit: int, out_beats: int,
               model: Any, max_cycles: int = 20_000_000) -> dict[str, float]:
    """``mp_zip2`` against ``model``: streams take turns (round robin, one cycle per turn,
    a stream that just issued sits out a cycle), a stream issues only while its beats in
    flight or buffered plus the request fit ``limit``, the request register holds a
    request until AR-ready, responses reach the stream's FIFO two cycles after R (the
    wrapper's response FIFO and the gather FIFO), and an output beat takes the heads of
    ``out_beats`` streams (one group per cycle, groups in turn; the sink is always ready).
    """
    streams = len(tag_requests)
    nxt = [0] * streams
    infl = [0] * streams
    fifo = [0] * streams
    stale = [False] * streams
    groups = streams // out_beats
    grp = rr = 0
    held: tuple[int, int, int] | None = None  # (tag, addr, beats) in the request register
    arrive: list[tuple[int, int]] = []  # (cycle visible, tag) of beats on their way in
    total = sum(len(r) for r in tag_requests.values())
    issued, first = 0, None
    for _ in range(max_cycles):
        out = model.begin_cycle()
        fire = held is not None and out["arready"]
        if held is not None and first is None:
            first = model.cycle
        tag, addr, beats = held or (0, 0, 1)
        model.end_cycle(held is not None, tag, addr, beats - 1, True)
        now = model.cycle
        if out["rvalid"]:
            arrive.append((now + 1, out["rid"]))
        while arrive and arrive[0][0] <= now:
            fifo[arrive.pop(0)[1]] += 1
        members = range(grp * out_beats, (grp + 1) * out_beats)
        if all(fifo[s] for s in members):
            for s in members:
                fifo[s] -= 1
                infl[s] -= 1
            grp = (grp + 1) % groups
        if fire:
            held = None
        reqs = tag_requests[rr]
        can = (not stale[rr] and nxt[rr] < len(reqs)
               and infl[rr] + reqs[nxt[rr]][1] <= limit)
        stale = [False] * streams
        load = can and held is None
        if load:
            a, b = reqs[nxt[rr]]
            held = (rr, a, b)
            nxt[rr] += 1
            infl[rr] += b
            stale[rr] = True
            issued += 1
        if load or not can:
            rr = (rr + 1) % streams
        if issued == total and held is None and not any(model.queues.values()) \
                and not arrive:
            break
    return _summary(model, first or 0)


def _summary(model: Any, first: int) -> dict[str, float]:
    beats = len(model.r_beat_cycles)
    cycles = model.r_beat_cycles[-1] - first + 1
    occ = sum(model.occ_history[first:])
    return {"port_efficiency": beats / cycles, "latency": occ / len(model.ar_log),
            "cycles": cycles}


# ── card points, predictions, report ───────────────────────────────────────────────────


def card_points(records: Path = RECORDS, since: str | None = None) -> list[dict[str, Any]]:
    """Every ``fpga`` sink run (latest per unit, role and params) whose job this module can
    rebuild: unit, role, knobs, the card's port efficiency and latency (Little's law), and
    whether it is from the bank sweep (``new``: knobs of ``points_banks_card.json``)."""
    sweep = sweep_keys()
    latest: dict[str, dict[str, Any]] = {}
    for line in records.read_text().splitlines():
        r = json.loads(line)
        prm = r.get("params", {})
        if (r["tier"] != "fpga" or prm.get("mode") != "sink" or r.get("variant")
                or "port_efficiency" not in r["metrics"] or prm.get("pattern") == "list"
                or "baseline_job" in prm or r["unit"] == "mp_dup"):
            continue
        if since and r["ts"] < since:
            continue
        knobs = {k: v for k, v in prm.items() if k not in NOT_KNOBS}
        m = r["metrics"]
        key = json.dumps([r["unit"], r["role"], knobs], sort_keys=True)
        latest[key] = {
            "unit": r["unit"], "role": r["role"], "knobs": knobs,
            "card": m["port_efficiency"]["value"],
            "latency": m["occ_mean"]["value"] * m["cycles"]["value"] / m["requests"]["value"],
            "cycles_per_request": m["cycles"]["value"] / m["requests"]["value"],
            "new": knobs.get("OUT_BEATS") == 2 and r["role"] == "candidate"
            and json.dumps([r["unit"], knobs], sort_keys=True) in sweep}
    return list(latest.values())


def sweep_keys() -> set[str]:
    """(unit, knobs as a record keeps them) of every point of the bank sweep."""
    from ..host import protocol
    from ..model import config

    p = config.params({"OUT_BEATS": 2})
    out = set()
    for spec in json.loads((HERE / "points_banks_card.json").read_text()):
        job = protocol.build_job(spec["unit"], spec["point"], p, spec.get("job_ref"))
        knobs = {k: v for k, v in job.point.items() if not isinstance(v, list | dict)}
        out.add(json.dumps([spec["unit"], {**knobs, "OUT_BEATS": 2}], sort_keys=True))
    return out


def is_held_out(pt: dict[str, Any]) -> bool:
    if is_fit(pt["unit"], pt["role"], pt["knobs"]):
        return False
    earlier = "OUT_BEATS" not in pt["knobs"] and pt["role"] == "candidate" and any(
        all(pt["knobs"].get(k) == v for k, v in f.items()) for f in EARLIER_FIT)
    return not earlier


def job_of(pt: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The golden job of a card point and the harness parameters it ran with."""
    from ..host import protocol
    from ..model import config

    knobs = dict(pt["knobs"])
    p = config.params({"OUT_BEATS": knobs.pop("OUT_BEATS")} if "OUT_BEATS" in knobs
                      else None)
    if pt["unit"] == "mp_passthrough" and "beats" in knobs and len(knobs) <= 2:
        return protocol.build_job("mp_passthrough", knobs, p), p
    if "streams" in knobs:
        job = protocol.build_job("mp_zip2", knobs, p)
    elif knobs.get("pattern") == "interleave":
        job = protocol.build_job("mp_index_gather", knobs, p, JOB_REF)
    else:
        job = protocol.build_job("mp_index_gather", knobs, p)
    if pt["role"] == "baseline":
        job = protocol.baseline_job(job, p)
    return job, p


def predict(pt: dict[str, Any], preset: str, **over: Any) -> dict[str, float]:
    """The fast stand-in for the simulation of one card point under ``preset``."""
    from agentsparse.hwtools.sim import AxiReadMemory

    from ..model import zip2

    job, p = job_of(pt)
    reqs = job.all_requests()
    mem = {a: b"" for off, n in reqs for a in range(off, off + p["BEAT_BYTES"] * n,
                                                    p["BEAT_BYTES"])}
    model = AxiReadMemory.preset(preset, mem, n_ids=1 << p["TAG_W"], seed=1, **over)
    if job.tag_requests is not None:
        limit = zip2.credit_limit(int(pt["knobs"].get("credit", 0)), p)
        return replay_zip(job.tag_requests, limit, p["OUT_BEATS"], model)
    return replay_list(job.requests, model)


def label(pt: dict[str, Any]) -> str:
    k = pt["knobs"]
    if "streams" in k:
        return (f"zip2 {k['streams']} streams, regions {_size(k['stride_pages'] * 4096)} "
                f"apart" + (f", credit {k['credit']}" if k.get("credit") else ""))
    if k.get("pattern") == "interleave":
        return (f"{k['regions']} regions {_size(k['spacing'])} apart, {k['block_beats']}-beat"
                + (f", group {k['group']}" if k.get("group", 1) > 1 else "") + ", one ID")
    if k.get("pattern") == "strided":
        return f"strided {k['block_beats']}-beat, {_size(k['stride'] * k['block_beats'] * 32)}"
    if "pattern" in k:
        return f"{k['pattern']} {k.get('block_beats', 4)}-beat" + (
            " (baseline)" if pt["role"] == "baseline" else "")
    return f"pass-through {k['beats']} beats"


def _size(n: int) -> str:
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20} MiB"
    if n > 1 << 20:
        return f"1 MiB + {_size(n - (1 << 20))}"
    return f"{n // 1024} KiB" if n >= 1024 and n % 1024 == 0 else f"{n} B"


def summarize(rows: list[tuple[dict[str, Any], dict[str, float]]], cols: tuple[str, ...]
              ) -> None:
    """Held-out mean |model / card - 1| per column over: the sweep, the earlier points,
    both; and the fit points."""
    groups = (("bank sweep, held out", lambda pt: pt["new"] and is_held_out(pt)),
              ("earlier sink points, held out", lambda pt: not pt["new"] and is_held_out(pt)),
              ("all held out", is_held_out),
              ("fit points", lambda pt: not is_held_out(pt)))
    for name, sel in groups:
        sub = [(pt, r) for pt, r in rows if sel(pt)]
        if not sub:
            continue
        print(f"{name} (n={len(sub)}):")
        for c in cols:
            ratios = [r[c] for _, r in sub if c in r]
            if not ratios:
                continue
            err = sum(abs(x - 1) for x in ratios) / len(ratios)
            g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            worst = max(ratios, key=lambda x: abs(math.log(x)))
            print(f"  {c:<16} mean |error| {err:.3f}   geomean {g:.3f}   worst {worst:.3f}"
                  f"   (n={len(ratios)})")


def fast(points: list[dict[str, Any]], verbose: bool) -> int:
    rows = []
    for pt in points:
        preds = {c: predict(pt, c)["port_efficiency"] for c in PRESETS}
        rows.append((pt, {c: v / pt["card"] for c, v in preds.items()}))
        if verbose:
            tag = "held" if is_held_out(pt) else "fit "
            print(f"{tag} {'new' if pt['new'] else 'old'}  card {pt['card']:.3f}  "
                  + "  ".join(f"{c.removeprefix('hbm_u280') or 'default'} {v:.3f}"
                              for c, v in preds.items()) + f"  {label(pt)}")
    summarize(rows, PRESETS)
    return 0


def from_records(points: list[dict[str, Any]], records: Path, verbose: bool) -> int:
    """sim_rtl / card per preset from the records (same params; the preset is
    ``params.memory``, latest record per point)."""
    from agentsparse import results

    sims: dict[tuple[str, str, str], float] = {}
    # active records with their preset (results.md); retracted ones left out
    for r in results.active(results.load(records)):
        prm = dict(r.get("params", {}))
        if (r["tier"] != "sim_rtl" or prm.get("mode") != "sink" or r.get("variant")
                or "port_efficiency" not in r["metrics"]):
            continue
        preset = prm.pop("memory")
        knobs = {k: v for k, v in prm.items() if k not in NOT_KNOBS}
        key = (json.dumps([r["unit"], r["role"], knobs], sort_keys=True), preset, "")
        sims[key] = r["metrics"]["port_efficiency"]["value"]
    rows = []
    for pt in points:
        k = json.dumps([pt["unit"], pt["role"], pt["knobs"]], sort_keys=True)
        ratio = {c: sims[(k, c, "")] / pt["card"] for c in PRESETS if (k, c, "") in sims}
        rows.append((pt, ratio))
        if verbose:
            print(f"{'held' if is_held_out(pt) else 'fit '} {'new' if pt['new'] else 'old'} "
                  f" card {pt['card']:.3f}  " + "  ".join(
                      f"{c.removeprefix('hbm_u280') or 'default'} {v * pt['card']:.3f}"
                      for c, v in ratio.items()) + f"  {label(pt)}")
    summarize(rows, PRESETS)
    return 0


PRICING = ("axi3_hbm_pc_256", "axi3_hbm_pc_256_banks", "axi3_hbm_pc_256_banks2")


def pricing(points: list[dict[str, Any]], verbose: bool) -> int:
    """Model-tier estimate / card per pricing profile (units that state a request list;
    ``mp_zip2`` states requests per tag and is not priced)."""
    from ..model.estimate import estimate

    rows = []
    for pt in points:
        job, p = job_of(pt)
        est = {c: estimate(job, p, "sink", profile=c) for c in PRICING}
        if any(v is None for v in est.values()):
            continue
        ratio = {c: v["port_efficiency"] / pt["card"] for c, v in est.items()}
        rows.append((pt, ratio))
        if verbose:
            print(f"{'held' if is_held_out(pt) else 'fit '} {'new' if pt['new'] else 'old'} "
                  f" card {pt['card']:.3f}  " + "  ".join(
                      f"{c.removeprefix('axi3_hbm_pc_256') or 'plain'} {v * pt['card']:.3f}"
                      for c, v in ratio.items()) + f"  {label(pt)}")
    summarize(rows, PRICING)
    return 0


def fit_row_open(points: list[dict[str, Any]]) -> float:
    """Grid-fit ``row_open`` of ``hbm_u280_banks2`` on the declared single-bank fit points
    (``dram_beat`` held at the pseudo-channel / port bandwidth ratio)."""
    fit = [pt for pt in points if is_fit(pt["unit"], pt["role"], pt["knobs"])
           and pt["unit"] == "mp_index_gather"]
    best: tuple[float, float] | None = None
    for ro10 in range(80, 161):
        err = sum(abs(predict(pt, "hbm_u280_banks2", row_open=ro10 / 10)["port_efficiency"]
                      / pt["card"] - 1) for pt in fit)
        if best is None or err < best[0]:
            best = (err, ro10 / 10)
    assert best is not None
    print(f"row_open fitted on {[label(pt) for pt in fit]}: {best[1]} cycles "
          f"(mean |error| on them {best[0] / len(fit):.4f})")
    return best[1]


def table(points: list[dict[str, Any]]) -> int:
    """The sweep as the mechanism is read: cycles per request and latency on the card."""
    for pt in sorted((p for p in points if p["new"]), key=label):
        print(f"  {pt['card']:.3f}  {pt['cycles_per_request']:6.2f} cyc/req  "
              f"lat {pt['latency']:5.0f}  {label(pt)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", nargs="?", const=str(RECORDS), metavar="FILE",
                    help="sim_rtl records against the card instead of the fast stand-in")
    ap.add_argument("--fit", action="store_true", help="refit row_open on the fit points")
    ap.add_argument("--table", action="store_true", help="the sweep in cycles per request")
    ap.add_argument("--pricing", action="store_true",
                    help="the request-pricing profiles (model tier) against the card")
    ap.add_argument("-v", "--verbose", action="store_true", help="every point")
    args = ap.parse_args(argv)
    points = card_points(Path(args.records) if args.records else RECORDS)
    if args.table:
        return table(points)
    if args.pricing:
        return pricing(points, args.verbose)
    if args.fit:
        fit_row_open(points)
        return 0
    if args.records:
        return from_records(points, Path(args.records), args.verbose)
    return fast(points, args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
