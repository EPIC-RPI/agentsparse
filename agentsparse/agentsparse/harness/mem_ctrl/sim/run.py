"""Run the model controller in simulation (tier ``sim_rtl``) from any Python environment.

- :func:`random_traffic`: the controller alone under seeded random traffic against the
  DRAM device model and its timing checker (``sim/test_mc_top.py``).
- :func:`simulate`: memory-path units in front of the controller (``sim/test_mc_unit.py``):
  each job is a unit's own ``job`` (the same Job the memory-path harness runs), with the
  chosen read- and request-slot modules; returns per-run counters and coefficients.

Each run renders its parameter header (``mc_params.svh`` and the matching memory-path
``mp_params.svh``) into its build directory, so points with different timing sets,
schedulers or slots compile separately and never touch the committed header.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path import kernel as mp_kernel

from ..model import config

HERE = Path(__file__).resolve().parent
RTL_DIR = HERE.parent / "rtl"
CONTROLLER = ("mc_timer", "mc_first_set", "mc_addr_map", "mc_pick_oldest", "mc_bank",
              "mc_banks", "mc_chan", "mc_queue", "mc_hits", "mc_policy", "mc_sched",
              "mc_refresh", "mc_cmd", "mc_split", "mc_rd_track", "mc_return", "mc_counters",
              "mc_front", "mc_scheduler", "mc_dram", "mc_core", "mc_back", "mc_top")
SLOT_UNITS = ("mc_req_pass", "mc_req_dedup", "mc_rd_pass", "mc_rd_mask")


def sources(p: dict[str, Any], extra: list[str | Path] = (), *, sim_top: bool = False
            ) -> list[Path]:
    """Library, controller and slot sources (built-in slots by name, a study's through
    ``extra``), plus the memory-path unit and the simulation top when ``sim_top``, with
    the library sources any of them uses (``lib.with_library``: a slot unit that
    instantiates a vendored cell brings the cell and its packages)."""
    out = [*lib.SOURCES.values(), *(RTL_DIR / f"{m}.sv" for m in CONTROLLER)]
    for slot in (p["REQ_SLOT"], p["RD_SLOT"]):
        if slot in SLOT_UNITS and RTL_DIR / f"{slot}.sv" not in out:
            out.append(RTL_DIR / f"{slot}.sv")
    if sim_top:
        out += mp_kernel.unit_sources([p["UNIT"]])
        out += [RTL_DIR / "mc_port.sv", RTL_DIR / "mc_sim_top.sv"]
    for src in extra:
        path = Path(src).resolve()
        if path not in out:
            out.append(path)
    return lib.with_library(out)


def _build(build_dir: str | Path | None, overrides: dict[str, Any] | None
           ) -> tuple[Path, Path, dict[str, Any]]:
    build = Path(build_dir or tempfile.mkdtemp(prefix="asp_mc_sim_")).resolve()
    gen = config.emit(build / "gen", overrides).parent
    return build, gen, config.params(overrides)


def random_traffic(overrides: dict[str, Any] | None = None, *, seed: int = 1,
                   beats: int = 1500, slot_cfg: int = 0, build_dir: str | Path | None = None,
                   timeout: int = 3600, reset_mid_traffic: bool = False) -> dict[str, Any]:
    """The controller alone under random traffic. ``{"ok", "result", "verdict"}``;
    ``{"ok": None, "skipped": why}`` without a simulator. ``reset_mid_traffic`` also runs
    the bench that resets the controller in mid-traffic (``test_mc_top.py``; skipped
    otherwise, so the per-call cost of the other tests does not include it)."""
    build, gen, p = _build(build_dir, overrides)
    out = build / "result.json"
    spec = build / "spec.json"
    spec.write_text(json.dumps({"params": overrides or {}, "seed": seed, "beats": beats,
                                "slot_cfg": slot_cfg, "out": str(out),
                                "reset_mid_traffic": bool(reset_mid_traffic)}))
    verdict = cocotb_run.run(top="mc_bench_top",
                             sources=[*sources(p), RTL_DIR / "mc_bench_top.sv"],
                             test_module="test_mc_top",
                             test_dir=HERE, build_dir=build, include_dirs=[gen],
                             env={"ASP_MC_SPEC": str(spec)}, timeout=timeout)
    if verdict.get("ok") is None:
        return verdict
    result = json.loads(out.read_text()) if out.exists() else None
    rst = out.with_suffix(".reset.json")
    return _done(build_dir, build, {"ok": bool(verdict.get("ok")), "result": result,
                                    "verdict": verdict, "params": p,
                                    "reset": json.loads(rst.read_text()) if rst.exists()
                                    else None, "build_dir": str(build)})


def simulate(jobs: list[dict[str, Any]], *, overrides: dict[str, Any] | None = None,
             extra_sources: list[str | Path] = (), build_dir: str | Path | None = None,
             timeout: int = 3600) -> dict[str, Any]:
    """Memory-path ``jobs`` (``{"unit", "point", "job_ref", "slot_cfg", "port", "seed"}``)
    through one compiled sim top: every job's unit must be ``overrides["UNIT"]`` (one
    unit per compile). Returns ``{"ok", "results": [...], "params", "verdict"}``."""
    build, gen, p = _build(build_dir, overrides)
    if any(j["unit"] != p["UNIT"] for j in jobs):
        raise ValueError(f"every job must use the compiled unit {p['UNIT']}")
    out = build / "results.json"
    if out.exists():
        out.unlink()
    spec = build / "spec.json"
    spec.write_text(json.dumps({"params": overrides or {}, "jobs": jobs, "out": str(out)},
                               indent=1))
    verdict = cocotb_run.run(top="mc_sim_top", sources=sources(p, extra_sources, sim_top=True),
                             test_module="test_mc_unit", test_dir=HERE, build_dir=build,
                             include_dirs=[gen], env={"ASP_MC_SPEC": str(spec)},
                             timeout=timeout)
    if verdict.get("ok") is None:
        return verdict
    res: dict[str, Any] = {"ok": bool(verdict.get("ok")), "verdict": verdict, "params": p,
                           "build_dir": str(build), "results": []}
    if out.exists():
        data = json.loads(out.read_text())
        res["results"] = data["results"]
        res["resets"] = data.get("resets", [])
    else:
        res["ok"] = False
    return _done(build_dir, build, res)


def _done(given: str | Path | None, build: Path, res: dict[str, Any]) -> dict[str, Any]:
    """A temporary build (no ``build_dir`` given) is removed when the run passed: a
    compiled controller is about 800 MB, and nothing cites a temporary directory."""
    if given is None and res.get("ok"):
        shutil.rmtree(build, ignore_errors=True)
        res["build_dir"] = None
    return res
