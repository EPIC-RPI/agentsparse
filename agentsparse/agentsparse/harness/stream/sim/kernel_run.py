"""The stream kernel in simulation: stream units in memory-path slots, fed from the
calibrated HBM model through the memory-path read adapter and drained by its drain
(``kernel.write_kernel``; the same generated RTL a card build would package), every
interface under the protocol monitor (``sim/test_st_krnl.py``).

    from agentsparse.harness.stream.sim.kernel_run import simulate_kernel
    out = simulate_kernel([{"st_unit": "st_rle", "n": 1024, "mean_run": 4, "mode": "drain"}],
                          units=["st_passthrough", "st_rle"],
                          overrides={"IN_W": 32, "OUT_W": 64})

A stream point is the unit's knobs plus ``st_unit`` (and ``mode`` / ``throttle`` /
``mem_seed`` / ``rsp_policy`` of the memory-path consumer and memory model; ``seed`` is
the unit's own knob, as on the card); ``mp_jobs`` adds
plain memory-path jobs (for units in ``mp_units``). Returns the memory-path results (one
per job, ``protocol_violations`` added) and the monitors' summaries.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.harness.lib import cocotb_run

from .. import kernel
from ..host.protocol import ENV_PARAMS

SIM_DIR = Path(__file__).parent
SLOT_JOB = "agentsparse.harness.stream.host.protocol::slot_job"
# The memory-path side of a point. ``seed`` is the unit's knob (its data), as on the card;
# the memory model's seed is ``mem_seed`` (passed to the memory-path job as its ``seed``).
# ``reset_after``: the kernel reset that many cycles into the job (``test_st_krnl.py``).
MP_KEYS = ("mode", "throttle", "mem_seed", "rsp_policy", "reset_after")


def simulate_kernel(points: list[dict[str, Any]], *, units: list[str],
                    overrides: dict[str, Any] | None = None,
                    mp_overrides: dict[str, Any] | None = None,
                    mp_units: list[str] = (), mp_jobs: list[dict[str, Any]] = (),
                    extra_sources: list[str | Path] = (),
                    build_dir: str | Path | None = None, timeout: int = 3600,
                    write: dict[str, Any] | None = None) -> dict[str, Any]:
    """``write``: the write side's timing, as the memory-path simulation takes it
    (``memory_path/sim/run.py``; none: ideal, what recorded cycles ran on). Without
    ``build_dir`` a temporary directory is used and removed when the run passed."""
    temp = build_dir is None
    build = Path(build_dir or tempfile.mkdtemp(prefix="asp_st_krnl_")).resolve()
    gen = kernel.write_kernel(build, units, overrides, mp_overrides, extra_sources,
                              extra_units=list(mp_units))
    kunits = gen["units"]
    jobs = []
    for pt in points:
        knobs = {k: v for k, v in pt.items() if k not in MP_KEYS}
        runs_on = "st_passthrough" if pt.get("st_as_baseline") else pt["st_unit"]
        jobs.append({"unit": kernel.slot_name(runs_on), "point": knobs,
                     "job_ref": SLOT_JOB, **{k: pt[k] for k in MP_KEYS if k in pt}})
        if "mem_seed" in jobs[-1]:
            jobs[-1]["seed"] = jobs[-1].pop("mem_seed")
    jobs += list(mp_jobs)
    out = build / "results.json"
    if out.exists():
        out.unlink()
    spec = build / "kspec.json"
    spec.write_text(json.dumps({"mp_params": mp_overrides or {}, "units": kunits,
                                "jobs": jobs, "out": str(out),
                                **({"write": write} if write else {})}, indent=1))
    env = {"ASP_ST_KSPEC": str(spec), ENV_PARAMS: json.dumps(overrides or {}),
           "ASP_MP_SPEC": str(spec)}
    saved = os.environ.get(ENV_PARAMS)
    os.environ[ENV_PARAMS] = env[ENV_PARAMS]  # the job builders, for this call only
    try:
        verdict = cocotb_run.run(top=gen["name"], sources=gen["sources"],
                                 test_module="test_st_krnl", test_dir=SIM_DIR,
                                 build_dir=build, include_dirs=gen["include_dirs"], env=env,
                                 timeout=timeout)
    finally:
        if saved is None:
            os.environ.pop(ENV_PARAMS, None)
        else:
            os.environ[ENV_PARAMS] = saved
    if verdict.get("ok") is None:
        return verdict
    result: dict[str, Any] = {"ok": bool(verdict.get("ok")), "build_dir": str(build),
                              "verdict": verdict, "params": gen["params"],
                              "mp_params": gen["mp_params"], "units": kunits}
    if out.exists():
        data = json.loads(out.read_text())
        result.update(results=data["results"], monitors=data["monitors"],
                      resets=data.get("resets", []))
    else:
        result.update(ok=False, results=[], monitors=[])
    if temp and result["ok"]:
        shutil.rmtree(build, ignore_errors=True)
        result["build_dir"] = None
    return result
