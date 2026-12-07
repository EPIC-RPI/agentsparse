"""Run units in the stream harness (tier ``sim_rtl``), from any Python environment.

    from agentsparse.harness.stream.sim.run import simulate
    out = simulate([{"unit": "st_rle", "point": {"n": 4096, "mean_run": 4},
                     "source": "random", "consumer": "check", "with_baseline": True}])

A points-file entry names a unit, its knobs (``point``, read by the unit's ``job``
function: built in for the harness's units, ``job_ref`` for a study's), the traffic
(``source`` full / pattern / random with ``source_pattern`` / ``source_prob``;
``consumer`` sink / throttled / check with ``throttle`` / ``ready_prob``; ``seed``), and
``with_baseline`` to also run the same input frame through ``st_passthrough`` under the same
traffic. Each unit is its own build (``kernel.generate_top``). Returns ``{"ok", "results":
[...], "params", ...}`` with results in points order (a unit's run, then its baseline), or
``{"ok": None, "skipped": why}`` without a simulator.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.harness.lib import cocotb_run

from .. import kernel
from ..model import config
from ..records import TRAFFIC_PARAMS

SIM_DIR = Path(__file__).parent
RUN_KEYS = (*TRAFFIC_PARAMS, "seed")


def expand(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Points into runs: each point's unit run, then (``with_baseline``) the baseline's."""
    runs: list[dict[str, Any]] = []
    for k, spec in enumerate(points):
        base = {"unit": spec["unit"], "point": spec.get("point", {}),
                "job_ref": spec.get("job_ref"), **{key: spec[key] for key in RUN_KEYS
                                                   if key in spec}}
        base.setdefault("seed", k)
        role = "baseline" if spec["unit"] == kernel.BASELINE else "candidate"
        runs.append({**base, "index": len(runs), "build": spec["unit"], "role": role})
        if spec.get("with_baseline"):
            runs.append({**base, "index": len(runs), "build": kernel.BASELINE,
                         "role": "baseline", "as_baseline": True, "paired": True})
    return runs


def simulate(points: list[dict[str, Any]], *, overrides: dict[str, Any] | None = None,
             extra_sources: list[str | Path] = (), include_dirs: list[str | Path] = (),
             build_dir: str | Path | None = None, timeout: int = 3600) -> dict[str, Any]:
    """Simulate the points (module docstring). ``extra_sources`` are a study unit's files,
    ``include_dirs`` its headers (after the harness header, which comes first)."""
    p = config.params(overrides)
    runs = expand(points)
    temp = build_dir is None  # removed again when the run passed (nothing cites it)
    build = Path(build_dir or tempfile.mkdtemp(prefix="asp_st_sim_")).resolve()
    results: dict[int, dict[str, Any]] = {}
    verdicts: dict[str, Any] = {}
    ok = True
    for unit in dict.fromkeys(r["build"] for r in runs):
        bdir = build / unit
        gen = kernel.write_build(bdir, unit, overrides, list(extra_sources))
        sources = [*kernel.harness_sources(), *kernel.unit_sources([unit], list(extra_sources)),
                   gen["top_file"]]
        out = bdir / "results.json"
        if out.exists():
            out.unlink()
        spec = bdir / "spec.json"
        mine = [r for r in runs if r["build"] == unit]
        spec.write_text(json.dumps({"params": overrides or {}, "unit": unit, "runs": mine,
                                    "out": str(out)}, indent=1))
        verdict = cocotb_run.run(top="st_top", sources=sources, test_module="test_st_top",
                                 test_dir=SIM_DIR, build_dir=bdir,
                                 include_dirs=[gen["include_dir"], *include_dirs],
                                 env={"ASP_ST_SPEC": str(spec)}, timeout=timeout)
        if verdict.get("ok") is None:
            return verdict
        verdicts[unit] = verdict
        ok &= bool(verdict.get("ok"))
        if out.exists():
            for r in json.loads(out.read_text())["results"]:
                results[r["index"]] = r
        else:
            ok = False
    ordered = [results[i] for i in sorted(results)]
    ok &= len(ordered) == len(runs)
    first = next(iter(verdicts.values()), {})
    if temp and ok:
        shutil.rmtree(build, ignore_errors=True)
    return {"ok": ok, "build_dir": None if temp and ok else str(build), "params": p,
            "results": ordered,
            "verdicts": verdicts, "tools": first.get("tools", {}),
            "log_tail": next((v.get("log_tail") for v in verdicts.values()
                              if not v.get("ok")), None)}
