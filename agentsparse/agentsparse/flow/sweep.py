"""``asp sweep``: regress at every point of a parameter grid, one table out.

Each point is a separate ``asp regress --set ... --json`` process with its own
``build/<point>/`` directory and generated headers, so points are independent and run in
parallel with ``-j``. A failing point is reported in the table and does not stop the
sweep. Records are appended by the points themselves (``results.append`` locks the file);
the table is a query over the records each point wrote (``results.table`` semantics), one
row per point.

**Baseline.** When the baseline is a point of the same unit (``study.toml [baseline]
params``, or ``--baseline-set``), the sweep also runs it: once per distinct combination of
the parameters the baseline does not set, recorded with ``role: baseline`` and with the
parameters of every candidate point it stands for, so ``vs_baseline`` pairs each candidate
with it. ``--role baseline`` runs only those baseline points; ``--no-baseline`` skips them.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import study as study_mod
from agentsparse.study import build_root

from . import params
from .records import ENV_VARIANT


def parse_grid(axes: list[str]) -> dict[str, list[Any]]:
    grid: dict[str, list[Any]] = {}
    for axis in axes:
        if "=" not in axis:
            raise ValueError(f"--grid expects NAME=V1,V2,..., got {axis!r}")
        name, values = axis.split("=", 1)
        grid[name] = [study_mod.parse_sets([f"{name}={v}"])[name]
                      for v in values.split(",") if v != ""]
        if not grid[name]:
            raise ValueError(f"--grid {name} has no values")
    return grid


def points(grid: dict[str, list[Any]], fixed: dict[str, Any]) -> list[dict[str, Any]]:
    names = list(grid)
    return [{**fixed, **dict(zip(names, combo, strict=True))}
            for combo in itertools.product(*(grid[n] for n in names))]


@dataclass
class Job:
    """One regress process of the sweep: a candidate point, or a baseline run that stands
    for the candidate points in ``record_as``."""

    overrides: dict[str, Any]
    role: str = "candidate"
    variant: str | None = None
    record_as: list[dict[str, Any]] = field(default_factory=list)


def baseline_jobs(root: Path, pts: list[dict[str, Any]], baseline: dict[str, Any],
                  variant: str | None) -> list[Job]:
    """The baseline runs of a sweep: one per distinct baseline point (the candidate's
    overrides with the baseline's values on top), each recorded with the effective
    parameters of every candidate point that maps to it."""
    jobs: dict[str, Job] = {}
    for pt in pts:
        values = params.effective(root, pt)
        over = params.baseline_overrides(pt, baseline, values)
        key = json.dumps(over, sort_keys=True, default=str)
        job = jobs.setdefault(key, Job(over, "baseline", variant))
        if values not in job.record_as:
            job.record_as.append(values)
    return list(jobs.values())


def _regress_point(root: Path, job: Job, through: str | None) -> dict[str, Any]:
    point = job.overrides
    cmd = [sys.executable, "-m", "agentsparse.cli", "-C", str(root), "regress", "--json",
           "--role", job.role]
    for k, v in point.items():
        cmd += ["--set", f"{k}={v}"]
    if through:
        cmd += ["--through", through]
    if job.record_as:
        out = build_root(root) / "sweep" / f"{params.point_name(point)}.record_as.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(job.record_as, indent=1) + "\n")
        cmd += ["--record-as", str(out)]
    env = dict(os.environ)
    env.pop(ENV_VARIANT, None)
    if job.variant:
        env[ENV_VARIANT] = job.variant
    env["PYTHONPATH"] = os.pathsep.join(
        [str(params.package_root()), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    started = time.monotonic()
    from agentsparse.hwtools import launch

    # a whole regress per point: no natural bound, so the launch layer's long one
    proc = launch.python(cmd[1:], exe=cmd[0], cwd=root, env=env,
                         timeout=launch.LONG_TIMEOUT_S)
    wall = round(time.monotonic() - started, 1)
    try:
        start = proc.stdout.index("{")
        result = json.loads(proc.stdout[start:])
    except ValueError:
        result = {"ok": False, "failed_step": "driver", "records": [],
                  "error": (proc.output or proc.why())[-2000:]}
    result["overrides"] = point
    result["wall_seconds"] = wall
    result["role"] = job.role
    if job.record_as:
        result["stands_for"] = len(job.record_as)
    return result


SUMMARY = {
    # column -> (link, tier, metric, estimated, unit is the study top)
    "lut": ("cost", "synth_fpga", "lut", False),
    "ff": ("cost", "synth_fpga", "ff", False),
    "dsp": ("cost", "synth_fpga", "dsp", False),
    "wns_ns": ("cost", "synth_fpga", "wns_ns", False),
    "lut_route": ("cost", "route_fpga", "lut", False),
    "wns_route_ns": ("cost", "route_fpga", "wns_ns", False),
    "lut_yosys": ("cost", "est_fpga", "lut", True),
    "lut_csynth": ("cost", "est_hls", "lut", True),
    "cycles_per_elem": ("function", None, "cycles_per_elem", None),
    "latency_cycles": ("function", None, "latency_cycles", None),
    # the co-simulation's own (worst call over the largest case's n, start-up included;
    # its shortest call), never in the two columns above, which are the RTL simulation's
    "cycles_per_elem_cosim": ("function", "cosim", "cycles_per_elem", None),
    "latency_cycles_cosim": ("function", "cosim", "latency_cycles", None),
}
# tiers a column of any tier (None above) does not read: since 2026-11-29 the hls
# co-simulation comes after sim_rtl, and its record would have replaced sim_rtl's figure
ANY_TIER_EXCEPT = frozenset({"cosim"})


def summarize(result: dict[str, Any], rows: dict[str, dict[str, Any]], top: str) -> dict[str, Any]:
    """One table row for a point from the records it wrote."""
    row: dict[str, Any] = dict(result["overrides"])
    row["role"] = result.get("role", "candidate")
    row["ok"] = bool(result.get("ok"))
    row["failed_step"] = result.get("failed_step") or ""
    recs = [rows[i] for i in result.get("records", []) if i in rows]
    if result.get("stands_for"):  # one copy per candidate point: summarize the first
        first = recs[0]["params"] if recs else None
        recs = [r for r in recs if r["params"] == first]
    for col, (link, tier, metric, est) in SUMMARY.items():
        for rec in reversed(recs):
            if rec["link"] != link or rec["unit"] != top or metric not in rec["metrics"]:
                continue
            if tier is not None and rec["tier"] != tier:
                continue
            if tier is None and rec["tier"] in ANY_TIER_EXCEPT:
                continue
            if est is not None and rec["estimated"] != est:
                continue
            row[col] = rec["metrics"][metric]["value"]
            break
    row["wall_s"] = result.get("wall_seconds")
    return row


def run(root: Path, grid: dict[str, list[Any]], *, fixed: dict[str, Any] | None = None,
        through: str | None = None, jobs: int = 1,
        echo: Callable[[str], None] | None = print, baseline: dict[str, Any] | None = None,
        role: str | None = None, variant: str | None = None,
        baseline_variant: str | None = None) -> dict[str, Any]:
    """Regress at every point of ``grid``. ``baseline``: the parameter values that make the
    unit its own baseline (``study.toml [baseline] params``); empty or ``None``: no
    baseline runs. ``role="baseline"`` runs only the baseline points."""
    from agentsparse import results

    say = echo or (lambda s: None)
    pts = points(grid, dict(fixed or {}))
    top = study_mod.load(root).top
    todo: list[Job] = []
    if role != "baseline":
        todo = [Job(pt, "candidate", variant) for pt in pts]
    if baseline:
        todo += baseline_jobs(root, pts, baseline, baseline_variant)
    elif role == "baseline":
        todo = [Job(pt, "baseline", variant or baseline_variant) for pt in pts]
    n_base = sum(j.role == "baseline" for j in todo)
    say(f"── sweep {len(todo) - n_base} point(s)"
        + (f" + {n_base} baseline run(s) ({', '.join(f'{k}={v}' for k, v in baseline.items())})"
           if baseline and n_base else "")
        + f", -j {jobs}, through {through or 'default'}")
    started = time.monotonic()
    out: list[dict[str, Any]] = []

    def one(job: Job) -> dict[str, Any]:
        r = _regress_point(root, job, through)
        verdict = "PASSED" if r.get("ok") else f"FAILED at {r.get('failed_step')}"
        what = (f" (baseline for {len(job.record_as)} point(s))" if job.record_as
                else " (baseline)" if job.role == "baseline" else "")
        say(f"   {params.point_name(job.overrides)}{what}: {verdict} ({r['wall_seconds']} s)")
        return r

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        out = list(pool.map(one, todo))
    wall = round(time.monotonic() - started, 1)
    by_id = {r["id"]: r for r in results.load(root)}
    rows = [summarize(r, by_id, top) for r in out]
    names = list(dict.fromkeys([*grid, *(baseline or {})]))
    cols = [*names, *(["role"] if n_base else []), "ok", "failed_step"]
    cols += [c for c in SUMMARY if any(c in r for r in rows)] + ["wall_s"]
    table = results.table(rows, columns=cols)
    say(table)
    say(f"── sweep wall time {wall} s; {sum(r['ok'] for r in rows)}/{len(rows)} points passed")
    gaps = sorted({g for r in out for g in r.get("gaps", [])})
    return {"ok": all(r["ok"] for r in rows), "wall_seconds": wall, "points": out,
            "rows": rows, "table": table, "gaps": gaps}
