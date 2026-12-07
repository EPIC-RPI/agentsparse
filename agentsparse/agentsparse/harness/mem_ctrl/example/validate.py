"""Validation (ii) of the mem-ctrl harness: the model controller configured as the site
card's HBM2 pseudo-channel (timing set ``hbm2_u280``, the deployed address map, all-bank
refresh every 3510 clocks), with the card's own points in front of it, compared on
**trends** with the card records already on disk
(``memory_path/example/results/records.jsonl``, tier ``fpga``, sink mode).

    python -m agentsparse.harness.mem_ctrl.example.validate --run [--configs frfcfs-q64 ...]
    python -m agentsparse.harness.mem_ctrl.example.validate --table

The controller runs at the memory clock (900 MHz, tCK 1.111 ns); the card's kernel port
runs at 300 MHz. Every point therefore runs with ``port = "u280"``: the consumer takes
one 32-byte beat every third controller cycle, the card port's rate, and
``port_efficiency_card`` = beats x 3 / cycles is read like the card's port efficiency.
Nothing is fitted: the controller configurations below are named before the run and
compared as they are. What the model leaves out (the platform's interconnect and its
17-burst limit, about 165 ns of the card's 287 ns round trip; the vendor's actual
scheduler; ECC scrubbing) is stated in the README, beside the table.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agentsparse import results

from .. import records
from ..sim.run import simulate

HERE = Path(__file__).resolve().parent
CARD = HERE.parents[1] / "memory_path" / "example" / "results" / "records.jsonl"
BANK_JOBS = "agentsparse.harness.memory_path.example.bank_jobs::job"
U280 = {"TIMING": "hbm2_u280", "ADDR_MAP": "u280", "REFRESH": 1}
PLATFORM = {"PORT_LIMIT": 17, "PORT_DELAY": 149}  # the card's 17 requests [M], ~165 ns [I]
CONFIGS: dict[str, dict[str, Any]] = {  # stated before the run; none is fitted
    # the pipelined controller with the return buffer the size of the window (as the
    # single-cycle controller of the first version: the comparison is the pipelining cost)
    "frfcfs-q16": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 16},
    "frfcfs-q32": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 32},
    "frfcfs-q64": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 64},  # the U280 reorder queue
    "frfcfs-q128": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 128},
    "fcfs-q64": {**U280, "SCHED": "fcfs", "QUEUE_DEPTH": 64},
    # a separate return buffer of 256 beats (8 KiB, about the card's 17 x 16 beats)
    "frfcfs-q16-r256": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 16, "RETURN_DEPTH": 256},
    "frfcfs-q32-r256": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 32, "RETURN_DEPTH": 256},
    "frfcfs-q64-r256": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 64, "RETURN_DEPTH": 256},
    "frfcfs-q128-r256": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 128, "RETURN_DEPTH": 256},
    # the platform in front: at most 17 requests out, 149 clocks (165 ns) more per beat
    "frfcfs-q64-r256-port": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 64,
                             "RETURN_DEPTH": 256, **PLATFORM},
    "frfcfs-q128-r256-port": {**U280, "SCHED": "frfcfs", "QUEUE_DEPTH": 128,
                              "RETURN_DEPTH": 256, **PLATFORM},
}
SINGLE_CYCLE = ("frfcfs-q16", "frfcfs-q32", "frfcfs-q64", "frfcfs-q128", "fcfs-q64")


def _ig(pattern: str, n: int, bb: int, **kw: Any) -> dict[str, Any]:
    return {"pattern": pattern, "n": n, "block_beats": bb, **kw}


def _regions(k: int, bb: int, spacing: int = 1 << 20, **kw: Any) -> dict[str, Any]:
    return {"regions": k, "spacing": spacing, "block_beats": bb, **kw}


# (trend, label, unit, point, job_ref): the card's points, unchanged
POINTS: list[tuple[str, str, str, dict[str, Any], str | None]] = [
    ("sequential", "pass-through 2 MiB", "mp_passthrough", {"beats": 65536}, None),
    ("locality", "contiguous 4-beat, uncoalesced", "mp_index_gather",
     _ig("contiguous", 4096, 4, coalesce=False), None),
    ("locality", "stride 2 (256 B apart), 4-beat", "mp_index_gather",
     _ig("strided", 4096, 4, stride=2), None),
    ("locality", "scattered 4-beat", "mp_index_gather", _ig("scattered", 4096, 4, seed=1), None),
    ("locality", "scattered 1-beat", "mp_index_gather", _ig("scattered", 4096, 1, seed=5), None),
    ("locality", "scattered 8-beat", "mp_index_gather", _ig("scattered", 4096, 8, seed=14), None),
    ("locality", "scattered 16-beat", "mp_index_gather", _ig("scattered", 4096, 16, seed=6),
     None),
    ("one bank", "16 KiB stride, 1-beat", "mp_index_gather", _ig("strided", 2048, 1, stride=512),
     None),
    ("one bank", "16 KiB stride, 4-beat", "mp_index_gather", _ig("strided", 2048, 4, stride=128),
     None),
    ("one bank", "16 KiB stride, 8-beat", "mp_index_gather", _ig("strided", 2048, 8, stride=64),
     None),
    ("one bank", "16 KiB stride, 16-beat", "mp_index_gather", _ig("strided", 2048, 16, stride=32),
     None),
    ("two banks", "8 KiB stride, 4-beat", "mp_index_gather", _ig("strided", 4096, 4, stride=64),
     None),
    ("two banks", "8 KiB stride, 8-beat", "mp_index_gather", _ig("strided", 4096, 8, stride=32),
     None),
    ("regions", "2 regions on one bank, 16-beat", "mp_index_gather", _regions(2, 16), BANK_JOBS),
    ("regions", "3 regions on one bank, 16-beat", "mp_index_gather", _regions(3, 16), BANK_JOBS),
    ("regions", "4 regions on one bank, 16-beat", "mp_index_gather", _regions(4, 16), BANK_JOBS),
    ("regions", "8 regions on one bank, 16-beat", "mp_index_gather", _regions(8, 16), BANK_JOBS),
    ("regions", "4 regions, 2 requests per turn", "mp_index_gather",
     _regions(4, 16, group=2), BANK_JOBS),
    ("regions", "4 regions 1 MiB + 4 KiB apart, 16-beat", "mp_index_gather",
     _regions(4, 16, spacing=(1 << 20) + 4096), BANK_JOBS),
    ("short regions", "2 regions on one bank, 1-beat", "mp_index_gather", _regions(2, 1),
     BANK_JOBS),
    ("short regions", "2 regions on one bank, 2-beat", "mp_index_gather", _regions(2, 2),
     BANK_JOBS),
    ("short regions", "2 regions on one bank, 4-beat", "mp_index_gather", _regions(2, 4),
     BANK_JOBS),
    ("short regions", "2 regions on one bank, 8-beat", "mp_index_gather", _regions(2, 8),
     BANK_JOBS),
    ("short regions", "4 regions 1 MiB + 1 KiB apart, 4-beat", "mp_index_gather",
     _regions(4, 4, spacing=(1 << 20) + 1024), BANK_JOBS),
    ("short regions", "4 regions 1 MiB + 4 KiB apart, 4-beat", "mp_index_gather",
     _regions(4, 4, spacing=(1 << 20) + 4096), BANK_JOBS),
]
SKIP = ("mode", "BEAT_W", "MAX_BURST", "OUT_BEATS")


def _key(unit: str, knobs: dict[str, Any]) -> tuple[str, str]:
    return unit, json.dumps({k: v for k, v in sorted(knobs.items()) if k not in SKIP})


def card_values() -> dict[tuple[str, str], float]:
    """Mean card port efficiency per (unit, point knobs), sink mode, every bitstream."""
    acc: dict[tuple[str, str], list[float]] = {}
    for r in results.active(results.load(CARD)):
        if r["tier"] != "fpga" or r["link"] != "behaviour" or r["params"].get("mode") != "sink":
            continue
        if "baseline_job" in r["params"] or "port_efficiency" not in r["metrics"]:
            continue
        acc.setdefault(_key(r["unit"], r["params"]), []).append(
            r["metrics"]["port_efficiency"]["value"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def run_config(name: str, build_root: Path) -> dict[str, Any]:
    over = CONFIGS[name]
    out: dict[str, Any] = {"config": name, "results": [], "ok": True}
    for unit in dict.fromkeys(u for _, _, u, _, _ in POINTS):
        jobs = [{"unit": u, "point": pt, "job_ref": ref, "port": "u280", "pair": label}
                for _, label, u, pt, ref in POINTS if u == unit]
        res = simulate(jobs, overrides={**over, "UNIT": unit},
                       build_dir=build_root / name / unit)
        if res.get("ok") is None:
            return {"config": name, "skipped": res.get("skipped")}
        out["ok"] &= bool(res["ok"])
        out["params"] = res["params"]
        out["tools"] = res["verdict"].get("tools", {})
        out["results"] += res["results"]
        shutil.rmtree(build_root / name / unit, ignore_errors=True)  # a compiled model is ~150 MB
    return out


def record(study: Path, runs: list[dict[str, Any]]) -> int:
    n = 0
    for run in runs:
        p = run["params"]
        for res in run["results"]:
            role = "baseline" if res["unit"] == "mp_passthrough" else "candidate"
            records.record_run(study, res, p, role=role, unit=res["unit"],
                               tools={**run.get("tools", {}), "harness": "mem-ctrl"},
                               variant=records.PIPELINED,
                               note=f"validation point: {res.get('pair')}; pipelined "
                                    f"scheduler; configuration {run['config']}")
            n += 1
    return n


def config_label(prm: dict[str, Any], variant: str | None) -> str:
    """The configuration a record ran: ``frfcfs-q64`` (pipelined, return buffer = window),
    ``frfcfs-q64-r256``, ``...-port`` (the platform in front), ``single:frfcfs-q64`` (the
    first version's single-cycle scheduler)."""
    label = f"{prm['SCHED']}-q{prm['QUEUE_DEPTH']}"
    if variant != records.PIPELINED:
        return "single:" + label
    if prm.get("RETURN_DEPTH", prm["QUEUE_DEPTH"]) != prm["QUEUE_DEPTH"]:
        label += f"-r{prm['RETURN_DEPTH']}"
    if prm.get("PORT_LIMIT"):
        label += "-port"
    return label


def table(study: Path, columns: list[str] | None = None) -> str:
    """Card against each configuration (``port_efficiency_card``), from the records, with
    the mean abs(model / card - 1) per configuration; and the pipelining cost (pipelined
    over single-cycle, same configuration and point)."""
    card = card_values()
    rows = results.select(results.load(study), tier="sim_rtl", link="behaviour")
    got: dict[tuple[str, str, str], float] = {}
    for r in rows:
        prm = r["params"]
        if prm.get("port") != "u280" or "port_efficiency_card" not in r["metrics"]:
            continue
        cfg = config_label(prm, r.get("variant"))
        knobs = {k: v for k, v in prm.items() if k not in records.CONTROLLER_KEYS
                 and k not in ("port", "slot_cfg")}
        got[(cfg, *_key(r["unit"], knobs))] = r["metrics"]["port_efficiency_card"]["value"]
    names = columns or [c for c in [*(f"single:{c}" for c in SINGLE_CYCLE), *CONFIGS]
                        if any(k[0] == c for k in got)]
    from agentsparse.harness.memory_path.host import protocol
    from agentsparse.harness.memory_path.model import config as mp_config

    lines = ["| Trend | Point | card | " + " | ".join(names) + " |",
             "|---|---|---|" + "---|" * len(names)]
    err: dict[str, list[float]] = {c: [] for c in names}
    cost: dict[str, list[float]] = {}
    for trend, label, unit, pt, ref in POINTS:
        key = _key(unit, protocol.build_job(unit, pt, mp_config.params(), ref).point)
        c = card.get(key)
        cells = []
        for cfg in names:
            v = got.get((cfg, *key))
            cells.append("" if v is None else f"{v:.3f}")
            if v is not None and c:
                err[cfg].append(abs(v / c - 1))
        for cfg in SINGLE_CYCLE:
            new, old = got.get((cfg, *key)), got.get((f"single:{cfg}", *key))
            if new and old:
                cost.setdefault(cfg, []).append(new / old)
        lines.append(f"| {trend} | {label} | {'' if c is None else f'{c:.3f}'} | "
                     + " | ".join(cells) + " |")
    lines.append("| | **mean abs(model / card - 1)** | | " + " | ".join(
        f"{sum(e) / len(e):.3f}" if e else "" for e in err.values()) + " |")
    if cost:
        lines.append("")
        lines.append("Pipelined over single-cycle, port efficiency, same configuration and "
                     "point: " + "; ".join(
                         f"{c}: mean {sum(v) / len(v):.3f}, min {min(v):.3f}, max {max(v):.3f}"
                         for c, v in cost.items()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", help="simulate and record")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--build-dir", default=str(HERE.parents[3] / "build" / "mc_validate"))
    ap.add_argument("--table", action="store_true", help="print the table from the records")
    ap.add_argument("-j", type=int, default=3, help="configurations simulated at once")
    args = ap.parse_args(argv)
    if args.run:
        with ThreadPoolExecutor(args.j) as ex:
            runs = list(ex.map(lambda c: run_config(c, Path(args.build_dir)), args.configs))
        for r in runs:
            if r.get("skipped"):
                print(f"skipped: {r['skipped']}")
                return 0
            bad = [x for x in r["results"] if not x["bit_exact"]]
            print(f"{r['config']}: {len(r['results'])} runs, {len(bad)} not bit-exact")
        print(f"{record(HERE, runs)} records appended to {HERE / 'results' / 'records.jsonl'}")
    if args.table or args.run:
        print(table(HERE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
