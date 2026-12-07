"""Run units in the memory-path wrapper against the calibrated memory model (tier
``sim_rtl``), from any Python environment.

    from agentsparse.harness.memory_path.sim.run import simulate
    out = simulate([{"unit": "mp_index_gather", "point": {"pattern": "scattered"},
                     "with_baseline": True}], units=["mp_passthrough", "mp_index_gather"])

Each job runs the unit (and, with ``with_baseline``, the pass-through baseline at the same
output volume) through the generated kernel top, the same RTL as the card. Returns
``{"ok", "results": [...], "params", ...}``: one result per run with the counters, the
coefficients (``port_efficiency``, ``beats_per_request``, ``requests``, ``gbps``),
``bit_exact`` and the memory model's own ground truth; ``{"ok": None, "skipped": why}``
without a simulator.

A run must be long enough for the request queue to reach steady state, or it measures the
ramp: :func:`steady_state` flags results whose busy time is under
``STEADY_CYCLES_PER_LATENCY`` memory round trips.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.harness.lib import cocotb_run
from agentsparse.hwtools.sim import AxiReadMemory

from .. import kernel

SIM_DIR = Path(__file__).parent
STEADY_CYCLES_PER_LATENCY = 20  # busy cycles >= 20 round trips, else the ramp dominates


def steady_state(result: dict[str, Any]) -> bool:
    return result["counters"]["busy_cycles"] >= (
        STEADY_CYCLES_PER_LATENCY * AxiReadMemory.HBM_U280["latency"])


def simulate(
    jobs: list[dict[str, Any]],
    *,
    units: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
    extra_sources: list[str | Path] = (),
    include_dirs: list[str | Path] = (),
    build_dir: str | Path | None = None,
    name: str = "mp_krnl",
    timeout: int = 3600,
    write: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate ``jobs`` (see the module docstring) on a kernel holding ``units`` (default:
    the baseline plus every unit the jobs name). Unit 0 is the baseline. ``include_dirs``
    (a study's ``hw/rtl/gen``) follow the harness header, which always comes first.

    ``write``: the write side's timing (``env.WRITE_KEYS``: AW/W back-pressure, B latency
    and jitter, commit-on-B), as the operator shell's simulation takes it; without it the
    write side is ideal, which every recorded cycle count ran on. Whatever ``write`` is,
    every job is checked for writes outside its output region, output never written (read
    as POISON), idle before its writes are acknowledged, its full output stream and the
    protocol monitors (``sim/test_mp_krnl.py``). A job with ``reset_after`` is reset mid
    run; its outcome is in ``resets``. ``build_dir`` is required in a study (its ``[build]
    dir``); without one a temporary directory is used and removed when the run passed."""
    units = list(units or dict.fromkeys([kernel.BASELINE, *(j["unit"] for j in jobs)]))
    if units[0] != kernel.BASELINE:
        raise ValueError(f"unit 0 must be the baseline {kernel.BASELINE}")
    temp = build_dir is None
    build = Path(build_dir or tempfile.mkdtemp(prefix="asp_mp_sim_"))
    gen = kernel.write_build(build, name, units, overrides, extra_sources)
    sources = [*kernel.harness_sources(), *kernel.unit_sources(units, list(extra_sources)),
               gen["top_file"]]
    out = build / "results.json"
    if out.exists():
        out.unlink()
    spec = build / "spec.json"
    spec.write_text(json.dumps({"params": overrides or {}, "units": units, "jobs": jobs,
                                "out": str(out), **({"write": write} if write else {})},
                               indent=1))
    verdict = cocotb_run.run(
        top=name, sources=sources, test_module="test_mp_krnl", test_dir=SIM_DIR,
        build_dir=build, include_dirs=[gen["include_dir"], *include_dirs],
        env={"ASP_MP_SPEC": str(spec)}, timeout=timeout,
    )
    if verdict.get("ok") is None:
        return verdict
    result: dict[str, Any] = {"ok": bool(verdict.get("ok")), "build_dir": str(build),
                              "verdict": verdict, "params": gen["params"], "units": units}
    if out.exists():
        data = json.loads(out.read_text())
        for r in data["results"]:
            r["steady_state"] = steady_state(r)
        result["results"] = data["results"]
        result["resets"] = data.get("resets", [])
        result["monitors"] = data.get("monitors", [])
    else:
        result["ok"] = False
        result["results"] = []
    if temp and result["ok"]:  # nothing cites a temporary build: removed when it passed
        shutil.rmtree(build, ignore_errors=True)
        result["build_dir"] = None
    return result
