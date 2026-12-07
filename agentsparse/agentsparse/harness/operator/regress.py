"""The ``harness`` step of ``asp regress`` for an operator study: every point of the
study's ``harness_points.json`` (and its baseline) through the whole operator kernel (the
shell, the unit select and the study's unit in the slot, the card's RTL) on the
``fastsim`` backend, against the calibrated HBM model, with the C++ protocol rules on and
the unit's property files bound in; each call compared with the golden model (and with a
capture's expected rows, and a writing unit's resident ranges read back with its
``golden_resident`` image when its workload names them); a record per call and, for
capture points and points with ``"per_frame": true``, per frame (tier ``sim_rtl``, link
``behaviour``; ``cli.record``).

Planned by ``flow.regress`` after ``prove`` when ``[harness] name = "operator"`` and the
study has a ``harness_points.json``; ``--through harness`` stops after it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentsparse.study import build_root

POINTS = "harness_points.json"


def planned(study: Any) -> bool:
    """Whether a study gets the step: an operator study with a points file."""
    return (study.harness.get("name") == "operator"
            and (Path(study.root) / POINTS).is_file())


def _with_overrides(points: list[dict[str, Any]], overrides: dict[str, Any], root: Path
                    ) -> list[dict[str, Any]]:
    """The points at a regress point (``--set``): every override that names a parameter of
    the point's unit is applied to the point (the build parameters render the unit's
    header for the kernel)."""
    from . import cli

    if not overrides:
        return points
    out = []
    for pt in points:
        u = cli._unit_for(pt["unit"], root)
        extra = {k: v for k, v in overrides.items() if k in u.param_defaults}
        out.append({**pt, "params": {**(pt.get("params") or {}), **extra}})
    return out


def run(root: Path, *, overrides: dict[str, Any] | None = None, build: Path,
        record: bool = True, labels: tuple[str | None, str | None] = (None, None)
        ) -> dict[str, Any]:
    """Run the step; returns ``{"status": pass|fail|skip, "detail", "data", "records"}``."""
    import json

    from agentsparse.hwtools.sim import provenance

    from . import cli, fastsim, units

    ok, why = fastsim.available()
    if not ok:
        return {"status": "skip", "detail": f"fastsim unavailable: {why}", "data": {},
                "records": 0}
    points = _with_overrides(json.loads((root / POINTS).read_text()), dict(overrides or {}),
                             root)
    bdir = build / "harness_fastsim"
    tools = {**provenance(), "backend": "fastsim"}
    from agentsparse import study as study_mod

    if study_mod.load(root).flavor == "hls":  # the unit's RTL is generated (flow.hls)
        from agentsparse.flow import hls as flow_hls

        tools.update(flow_hls.record_tools(flow_hls.read_manifest(build_root(root) / "default")))
    written: list[dict[str, Any]] = []
    count = {"n": 0}

    def on_point(point_runs: list[dict[str, Any]]) -> None:  # records survive a later failure
        if record and point_runs:
            count["n"] += cli.record(root, point_runs, "sim_rtl", tools, labels, [str(bdir)],
                                     written)

    try:
        runs = cli.run_points(points, "fastsim", root, {"build_dir": bdir}, on_point=on_point)
    except cli.BaselineError as exc:
        return {"status": "fail", "detail": str(exc), "data": {}, "records": count["n"],
                "written": written}
    except (Exception, SystemExit) as exc:  # a simulation that failed, or a pre-flight
        return {"status": "fail", "detail": f"{type(exc).__name__}: {exc}"
                + (f" ({count['n']} records of the points before it kept)" if count["n"] else ""),
                "data": {}, "records": count["n"], "written": written}
    n = count["n"]
    frames = sum(len(r.get("per_frame") or []) for r in runs)
    ranges = sum(len(r.get("resident") or {}) for r in runs)  # readback (golden_resident)
    bad = [r for r in runs if not r["bit_exact"]]
    cand = [r for r in runs if r["role"] == "candidate"]
    base = [r for r in runs if r["role"] == "baseline"]
    detail = (f"{len(cand)} call(s) + {len(base)} baseline on fastsim, "
              f"{'all' if not bad else len(runs) - len(bad)} bit-exact"
              + (f", {frames} per-frame results" if frames else "")
              + (f", written memory judged in {ranges} resident ranges" if ranges else "")
              + (f"; {n} records" if record else ""))
    if bad:
        detail += "; NOT bit-exact: " + ", ".join(f"{r['unit']} {r['role']} {r['params']}"
                                                  for r in bad)
    rows = [{"unit": r["unit"], "role": r["role"], "params": r["params"],
             "bit_exact": r["bit_exact"],
             "cycles": r["counters"].get("busy_cycles"),
             "bytes_read": r["counters"].get("res_beats_delivered", 0)
             * units.slot_params()["BEAT_BYTES"],
             "frames": len(r.get("per_frame") or [])} for r in runs]
    return {"status": "fail" if bad else "pass", "detail": detail, "data": {"runs": rows},
            "records": n, "written": written}
