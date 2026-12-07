"""Runner for the slice-layout sweep (``slices/sweep.py``): simulation in parallel shards,
the card point by point, rows to a JSON-lines file, records, and the comparison table.

    python -m agentsparse.harness.memory_path.slices.run points --out DIR
    python -m agentsparse.harness.memory_path.slices.run sim --out rows_sim.jsonl \\
        [--points FILE] [--workers 4] [--memory hbm_u280_banks2]
    flock <card lock> python -m agentsparse.harness.memory_path.slices.run card \\
        --xclbin <build>/mp_krnl.xclbin --out rows_card.jsonl [--max-minutes 55]
    python -m agentsparse.harness.memory_path.slices.run record --rows FILE [--estimate]
    python -m agentsparse.harness.memory_path.slices.run table --sim FILE --card FILE

Both ``sim`` and ``card`` append one row per point as soon as it is measured and skip
points already in the file with a bit-exact result, so either is safe to re-run after an
interruption: it resumes. ``card`` runs one point per process, exactly as ``asp deploy
run`` does (XRT holds the xclbin lock past device close), stops after ``--max-minutes``
or after ``--max-fail-streak`` failures in a row, and records nothing: ``record`` turns
rows into evidence records of the study beside this file (once per row; a sidecar file
lists what was recorded). Each card row keeps, per run, the identity of what ran
(``harness.cli.card_tools``: the bitstream's sha256 and UUID, the UUID the card held,
read while the command holds the card); rows written before 2026-11-25 have none and
record without it (before the identity cutoff only). Simulation runs the same RTL as
the bitstream at the bitstream's parameters (``OUT_BEATS = 2`` on the current one, read
from its build.json by ``card``; ``sim`` takes ``--set``), so the two tiers pair point
for point.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import queue
import shlex
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch

from ..model import index_gather
from . import jobs, sweep

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[3]
STUDY = HERE  # the study.toml beside this file
SIM_PARAMS = {"OUT_BEATS": 2}  # the current bitstream's (README, *Current bitstream*)
UNITS = ["mp_passthrough", "mp_index_gather"]


# ── rows ────────────────────────────────────────────────────────────────────────────────


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut by an interrupted write; its point re-runs
    return out


def done_keys(path: str | Path) -> set[str]:
    return {r["key"] for r in read_rows(path) if r.get("ok")}


def append_row(path: str | Path, row: dict[str, Any]) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def latest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The last bit-exact row of every key."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("ok"):
            out[r["key"]] = r
    return out


def load_specs(path: str | None, default: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text()) if path else default


# ── points ──────────────────────────────────────────────────────────────────────────────


def cmd_points(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, specs in (("points_card.json", sweep.card_specs()),
                        ("points_sim.json", sweep.sim_specs()),
                        ("points_pad_card.json", sweep.pad_card_specs()),
                        ("points_pad_sim.json", [sweep.spec(p, baseline=False)
                                                 for p in sweep.pad_points()])):
        (out / name).write_text("[\n" + ",\n".join(json.dumps(s) for s in specs) + "\n]\n")
        print(f"{out / name}: {len(specs)} specs")
    return 0


# ── simulation ──────────────────────────────────────────────────────────────────────────


def cmd_shard(args: argparse.Namespace) -> int:
    """One shard in this process (the ``sim`` workers call it): simulate, write JSON."""
    from ..sim.run import simulate

    specs = json.loads(Path(args.specs).read_text())
    out = simulate(specs, units=UNITS, overrides=json.loads(args.set_json) or None,
                   build_dir=args.build_dir, timeout=args.timeout)
    Path(args.out).write_text(json.dumps(out, default=str))
    return 0


def _split(specs: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [specs[i:i + size] for i in range(0, len(specs), size)]


def _rows_of_shard(specs: list[dict[str, Any]], out: dict[str, Any], preset: str
                   ) -> list[dict[str, Any]]:
    """One row per spec from a shard's results (unit run, then its baseline run)."""
    res = list(out.get("results", []))
    rows, k = [], 0
    tools = (out.get("verdict") or {}).get("tools", {})
    for s in specs:
        n = 2 if s.get("with_baseline") else 1
        runs = res[k:k + n]
        k += n
        if len(runs) < n:
            break  # the shard stopped early: the rest re-run
        if not s.get("control") and \
                runs[0]["point"] != jobs.plan(s["point"]).knobs | {"pattern": "slices"}:
            raise RuntimeError(f"shard results out of step at {s['point']}")
        rows.append({"key": sweep.spec_key(s), "spec": s, "tier": "sim_rtl",
                     "memory": preset, "ok": all(r["bit_exact"] for r in runs),
                     "runs": runs, "params": out.get("params"), "tools": tools,
                     "family": sweep.spec_family(s), "t": time.time()})
    return rows


def cmd_sim(args: argparse.Namespace) -> int:
    specs = load_specs(args.points, sweep.sim_specs())
    if args.limit:
        specs = specs[:args.limit]
    have = done_keys(args.out)
    todo = [s for s in specs if sweep.spec_key(s) not in have]
    print(f"{len(specs)} specs, {len(specs) - len(todo)} already in {args.out}, "
          f"{len(todo)} to simulate on {args.memory} with {args.workers} worker(s)")
    if not todo:
        return 0
    work = Path(args.work_dir or tempfile.mkdtemp(prefix="asp_slices_sim_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    dirs: queue.Queue[Path] = queue.Queue()
    for w in range(args.workers):
        dirs.put(work / f"w{w}")
    env = dict(os.environ)
    env["ASP_MP_MEMORY"] = args.memory
    env["PYTHONPATH"] = os.pathsep.join([str(PACKAGE_ROOT), env.get("PYTHONPATH", "")])
    overrides = {**SIM_PARAMS, **dict(kv.split("=", 1) for kv in args.set or [])}
    overrides = {k: int(v) for k, v in overrides.items()}
    t0 = time.time()
    failed = 0

    def one(i: int, shard: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        d = dirs.get()
        try:
            spec_file, out_file = work / f"shard{i}.json", work / f"shard{i}.out.json"
            spec_file.write_text(json.dumps(shard))
            cmd = [sys.executable, "-m", "agentsparse.harness.memory_path.slices.run",
                   "shard", "--specs", str(spec_file), "--build-dir", str(d), "--out",
                   str(out_file), "--set-json", json.dumps(overrides),
                   "--timeout", str(args.timeout)]
            proc = launch.python(cmd[1:], exe=cmd[0], env=env, timeout=launch.LONG_TIMEOUT_S)
            if not out_file.exists():
                return [], (proc.output or proc.why())[-1500:]
            out = json.loads(out_file.read_text())
            if out.get("ok") is None:
                return [], f"skipped: {out.get('skipped')}"
            why = "" if out.get("ok") else str(out.get("verdict", {}).get("log_tail", ""))[-800:]
            return _rows_of_shard(shard, out, args.memory), why
        finally:
            dirs.put(d)

    shards = _split(todo, args.shard_size)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, i, sh): i for i, sh in enumerate(shards)}
        done = 0
        for fut in cf.as_completed(futs):
            rows, why = fut.result()
            for r in rows:
                append_row(args.out, r)
                failed += not r["ok"]
                done += 1
            if why:
                print(f"shard {futs[fut]}: {why}")
            print(f"[{time.time() - t0:7.0f} s] {done}/{len(todo)} points", flush=True)
    left = len(todo) - done
    print(f"done in {time.time() - t0:.0f} s: {done} rows, {failed} not bit-exact, "
          f"{left} missing (re-run to resume); build dirs under {work}")
    return 1 if failed or left else 0


# ── the card ────────────────────────────────────────────────────────────────────────────


def cmd_card(args: argparse.Namespace) -> int:
    from agentsparse.harness.cli import _xrt_setup, bitstream_build, card_tools
    from agentsparse.hwtools import xrt
    from agentsparse.results.card_identity import emulation_refusal

    emulated = emulation_refusal()
    if emulated:
        print(f"slices card: {emulated}. Nothing was run.")
        return 2
    xclbin = Path(args.xclbin).resolve()
    # the build that made this bitstream (asp deploy run's rule): --build-json may name
    # only that build.json or an identical copy
    bjson, build = bitstream_build(xclbin, None)
    if args.build_json and Path(args.build_json).resolve() != bjson.resolve() and \
            json.loads(Path(args.build_json).read_text()) != build:
        raise SystemExit(f"--build-json {args.build_json} is not the build.json beside "
                         f"{xclbin}: the parameters come from the build that made it")
    if sweep.UNIT not in build["units"]:
        raise SystemExit(f"{xclbin} holds {build['units']}, not {sweep.UNIT}")
    setup = _xrt_setup()
    if not setup:
        raise SystemExit("XRT setup script not found (site key xrt_setup or xbutil's tree)")
    clk = args.clk_mhz or build.get("achieved_mhz") or build["clk_mhz"]
    specs = load_specs(args.points, sweep.card_specs())
    if args.limit:
        specs = specs[:args.limit]
    have = done_keys(args.out)
    todo = [s for s in specs if sweep.spec_key(s) not in have]
    print(f"{len(specs)} specs, {len(specs) - len(todo)} already in {args.out}, "
          f"{len(todo)} to run on card {args.card} ({xclbin}, {clk} MHz)", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(PACKAGE_ROOT), env.get("PYTHONPATH", "")])
    tools = {"xrt": str(xrt.check().get("version") or "unknown"), "clk_mhz": str(clk)}
    t0 = time.time()
    failed = streak = ran = 0
    for s in todo:
        if time.time() - t0 > 60 * args.max_minutes:
            print(f"stopping after {args.max_minutes} min; re-run the same command to resume")
            break
        cmd = [sys.executable, "-m", "agentsparse.harness.memory_path.host.run_point",
               "--xclbin", str(xclbin), "--build-json", str(bjson), "--card", str(args.card),
               "--unit", s["unit"], "--point", json.dumps(s["point"]), "--mode", s["mode"],
               "--clk-mhz", str(clk)]
        if s.get("job_ref"):
            cmd += ["--job-ref", s["job_ref"]]
        if s.get("with_baseline"):
            cmd.append("--with-baseline")
        shell = f"source {shlex.quote(setup)} >/dev/null 2>&1; exec {shlex.join(cmd)}"
        t1 = time.time()
        proc = launch.shell(shell, env=env, timeout=args.timeout)
        if proc.timed_out:
            result, why, tail = None, f"timed out after {args.timeout} s", ""
        else:
            result, why = xrt._parse_result_line(proc.stdout)
            tail = (proc.output or proc.why())[-1500:]
        ok = bool(result and result.get("ok"))
        ran += 1
        if result is not None:  # what ran, read now, while this command holds the card lock
            for r in result.get("runs") or []:
                r["card_tools"] = card_tools(xclbin, result, build, None,
                                                r.get("unit") or s["unit"], None)
        row = {"key": sweep.spec_key(s), "spec": s, "tier": "fpga", "ok": ok,
               "result": result, "params": build["params"], "tools": tools,
               "family": sweep.spec_family(s), "wall_s": time.time() - t1,
               "t": time.time()}
        if not ok:
            row["error"] = why or "not bit-exact"
            row["tail"] = tail
        append_row(args.out, row)
        if ok:
            streak = 0
            pe = result["runs"][0]["port_efficiency"]
            print(f"[{time.time() - t0:6.0f} s] {ran}/{len(todo)} {row['key']} pe {pe:.3f}",
                  flush=True)
        else:
            failed += 1
            streak += 1
            print(f"[{time.time() - t0:6.0f} s] {ran}/{len(todo)} FAILED {row['key']}: "
                  f"{row['error']}\n{tail}", flush=True)
            if streak >= args.max_fail_streak:
                print(f"{streak} failures in a row: stopping")
                break
    left = len(todo) - ran
    print(f"card: {ran} points in {time.time() - t0:.0f} s, {failed} failed, {left} left")
    return 1 if failed else (3 if left else 0)


# ── records ─────────────────────────────────────────────────────────────────────────────


def cmd_record(args: argparse.Namespace) -> int:
    from agentsparse.harness.cli import _record

    side = Path(str(args.rows) + ".recorded")
    seen = set(json.loads(side.read_text())) if side.exists() else set()
    rows = [r for r in latest(read_rows(args.rows)).values()]
    n = 0
    for r in rows:
        tag = f"{r['tier']}|{r['key']}"
        if tag in seen:
            continue
        if r["tier"] == "fpga":
            runs = r["result"]["runs"]
            for x in runs:
                x["clk_mhz"] = r["result"]["clk_mhz"]
            n += _record(STUDY, runs, r["params"], "fpga", r["tools"], [],
                         [r["result"]["xclbin"]], False)
        else:
            n += _record(STUDY, r["runs"], r["params"], "sim_rtl", r["tools"], [r["spec"]],
                         [], args.estimate)
        seen.add(tag)
    side.write_text(json.dumps(sorted(seen)))
    print(f"{n} records appended to {STUDY / 'results' / 'records.jsonl'}")
    return 0


# ── comparison ──────────────────────────────────────────────────────────────────────────


def run_of(row: dict[str, Any], role: str = "candidate") -> dict[str, Any] | None:
    runs = row["runs"] if row["tier"] != "fpga" else row["result"]["runs"]
    return next((x for x in runs if x["role"] == role), None)


def model_estimate(point: dict[str, Any], memory: str = "hbm_u280_banks2"
                   ) -> dict[str, Any] | None:
    """The ``model``-tier price of a point's golden request list (the preset's pricing
    profile), without building the data image."""
    from ..model import config
    from ..model.estimate import MEMORY_PROFILE, estimate
    from ..model.job import Job

    p = config.params(SIM_PARAMS)
    pl = jobs.plan(point)
    idx = [o // pl.block for o in pl.offsets]
    reqs = index_gather.requests(idx, pl.block // jobs.BEAT_BYTES, True, p)
    out_bytes = -(-len(idx) * pl.block // p["OUT_BYTES"]) * p["OUT_BYTES"]
    job = Job(unit=sweep.UNIT, image=b"", cfg_len=len(idx), cfg_user=0,
              expected=bytes(out_bytes), requests=reqs)
    return estimate(job, p, "sink", profile=MEMORY_PROFILE[memory])


def point_table(sim: dict[str, dict[str, Any]], card: dict[str, dict[str, Any]],
                model: bool = False) -> list[dict[str, Any]]:
    """One line per point: knobs, bytes, requests, cycles and port efficiency per tier
    (and the pricing model's, with ``model``)."""
    out = []
    for key in sorted(set(sim) | set(card), key=lambda k: (k.count("#"), k)):
        row = sim.get(key) or card[key]
        if row["spec"].get("control"):
            continue
        pt = row["spec"]["point"]
        pl = jobs.plan(pt)
        line: dict[str, Any] = {"key": key, "family": sweep.family_of(pt),
                                **pl.knobs, "query_bytes": jobs.query_bytes(
                                    pl.knobs["pages"], pt.get("mix", "even"),
                                    pl.knobs["granule"])}
        for tier, src in (("sim", sim), ("card", card)):
            r = src.get(key)
            c = run_of(r) if r else None
            b = run_of(r, "baseline") if r else None
            if c is None:
                continue
            line.update({"bytes": c["counters"]["beats_delivered"] * jobs.BEAT_BYTES,
                         "requests": c["counters"]["requests"],
                         f"{tier}_cycles": c["counters"]["busy_cycles"],
                         f"{tier}_pe": c["port_efficiency"],
                         f"{tier}_lat": (c["counters"].get("occ_sum", 0)
                                         / max(c["counters"]["requests"], 1))})
            if b is not None:
                line[f"{tier}_base_pe"] = b["port_efficiency"]
                line[f"{tier}_base_cycles"] = b["counters"]["busy_cycles"]
        if model and (est := model_estimate(pt)) is not None:
            line["model_pe"] = est["port_efficiency"]
            line["model_cycles"] = est["cycles"]
        for low in ("sim", "model"):
            if f"{low}_pe" in line and "card_pe" in line:
                line[f"{low}_over_card"] = line[f"{low}_pe"] / line["card_pe"]
        out.append(line)
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def summary(lines: list[dict[str, Any]], by: tuple[str, ...], fam: str,
            metric: str) -> list[tuple[tuple[Any, ...], float, int]]:
    acc: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for ln in lines:
        if ln["family"] == fam and metric in ln:
            acc[tuple(ln[k] for k in by)].append(ln[metric])
    return [(k, _mean(v), len(v)) for k, v in sorted(acc.items())]


def cmd_table(args: argparse.Namespace) -> int:
    sim = latest(read_rows(args.sim)) if args.sim else {}
    card = latest(read_rows(args.card)) if args.card else {}
    lines = point_table(sim, card, args.model)
    if args.csv:
        cols = sorted({k for ln in lines for k in ln})
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(lines)
        print(f"{len(lines)} points to {args.csv}")
    print("controls (port efficiency; earlier card: scattered4 0.687-0.692, stride16k 0.717,"
          " regions4bank 0.947)")
    for key in sorted(k for k in set(sim) | set(card) if k.startswith("control:")):
        vals = []
        for tier, src in (("sim", sim), ("card", card)):
            r = src.get(key) or src.get(key.split("#")[0])
            c = run_of(r) if r else None
            vals.append(f"{tier} {c['port_efficiency']:.4f}" if c else f"{tier} -")
        print(f"  {key:<28} " + "  ".join(vals))
    metrics = [m for m in ("card_pe", "sim_pe", "model_pe", "sim_over_card",
                           "model_over_card")
               if any(m in ln for ln in lines)]
    for fam, by in (("steady", ("granule", "layout")), ("streams", ("streams", "layout")),
                    ("streams", ("granule", "layout")), ("turn", ("turn", "layout")),
                    ("subburst", ("granule", "layout", "streams")),
                    ("seed", ("streams", "layout"))):
        print(f"\n{fam} by {'/'.join(by)}")
        cols = {m: dict((k, (v, n)) for k, v, n in summary(lines, by, fam, m))
                for m in metrics}
        keys = sorted({k for m in metrics for k in cols[m]})
        print("  " + " ".join(f"{b:>12}" for b in by) + "".join(f"{m:>14}" for m in metrics)
              + "      n")
        for k in keys:
            vals = "".join(f"{cols[m][k][0]:14.4f}" if k in cols[m] else f"{'-':>14}"
                           for m in metrics)
            n = max(cols[m][k][1] for m in metrics if k in cols[m])
            print("  " + " ".join(f"{x!s:>12}" for x in k) + vals + f"{n:7d}")
    return 0


# ── command line ────────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pts = sub.add_parser("points", help="write points_card.json and points_sim.json")
    pts.add_argument("--out", default=str(HERE))
    sim = sub.add_parser("sim", help="simulate the sweep in parallel shards")
    sim.add_argument("--out", required=True, help="rows file (JSON lines), resumed")
    sim.add_argument("--points", help="specs file (default: sweep.sim_specs())")
    sim.add_argument("--workers", type=int, default=4)
    sim.add_argument("--shard-size", type=int, default=24)
    sim.add_argument("--memory", default="hbm_u280_banks2")
    sim.add_argument("--set", action="append", metavar="K=V")
    sim.add_argument("--work-dir", help="build directories (default: a temporary one)")
    sim.add_argument("--timeout", type=int, default=3600, help="seconds per shard")
    sim.add_argument("--limit", type=int, help="the first N specs only")
    sh = sub.add_parser("shard", help=argparse.SUPPRESS)
    sh.add_argument("--specs", required=True)
    sh.add_argument("--build-dir", required=True)
    sh.add_argument("--out", required=True)
    sh.add_argument("--set-json", default="{}")
    sh.add_argument("--timeout", type=int, default=3600)
    card = sub.add_parser("card", help="run the sweep on the card, point by point")
    card.add_argument("--xclbin", required=True)
    card.add_argument("--build-json", help="default: build.json beside the xclbin")
    card.add_argument("--out", required=True, help="rows file (JSON lines), resumed")
    card.add_argument("--points", help="specs file (default: sweep.card_specs())")
    card.add_argument("--card", type=int, default=0)
    card.add_argument("--clk-mhz", type=float)
    card.add_argument("--timeout", type=int, default=120, help="seconds per point")
    card.add_argument("--max-minutes", type=float, default=55)
    card.add_argument("--max-fail-streak", type=int, default=5)
    card.add_argument("--limit", type=int, help="the first N specs only")
    rec = sub.add_parser("record", help="rows -> records of the study beside this file")
    rec.add_argument("--rows", required=True)
    rec.add_argument("--estimate", action="store_true", help="also model-tier estimates")
    tab = sub.add_parser("table", help="compare simulation and card rows")
    tab.add_argument("--sim")
    tab.add_argument("--card")
    tab.add_argument("--csv", help="write every point to this CSV")
    tab.add_argument("--model", action="store_true", help="add the pricing model's price")
    args = ap.parse_args(argv)
    return {"points": cmd_points, "sim": cmd_sim, "shard": cmd_shard, "card": cmd_card,
            "record": cmd_record, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
