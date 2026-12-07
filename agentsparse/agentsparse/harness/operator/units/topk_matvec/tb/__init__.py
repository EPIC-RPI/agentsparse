"""Module testbenches of the top-k matvec unit: ``tb/<module>/test_<module>.py``, one per
module, run by :func:`run_module_tb` (the repository's tests) or by ``asp regress`` from
the unit directory (a study layout). Every source in ``hw/rtl`` is passed and Verilator
elaborates only the module under test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse.flow import params as flow_params
from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path.model import config as mp_config

UNIT_DIR = Path(__file__).resolve().parents[1]
RTL_DIR = UNIT_DIR / "hw" / "rtl"
GEN_DIR = RTL_DIR / "gen"
TB_DIR = Path(__file__).parent
MODULES = ("tkm_loader", "tkm_front", "tkm_select",
           "tkm_issue", "tkm_mac", "tkm_drain", "tkm_fetch", "tkm_back", "op_topk_matvec")


def sources() -> list[Path]:
    """The unit's RTL and the library modules it instantiates."""
    return lib.with_library(sorted(RTL_DIR.glob("*.sv")))


def headers(build_dir: str | Path, overrides: dict[str, Any] | None = None,
            harness: dict[str, Any] | None = None) -> Path:
    """The include directory for a point: the committed ``hw/rtl/gen`` at the defaults,
    else both headers rendered into ``build_dir/gen``."""
    if not overrides and not harness:
        return GEN_DIR
    gen = Path(build_dir) / "gen"
    values = flow_params.effective(UNIT_DIR, overrides)
    flow_params.write_header(gen / "params.svh", flow_params.render("rtl", values))
    mp_config.emit(gen, harness)
    return gen


def run_module_tb(module: str, build_dir: str | Path,
                  overrides: dict[str, Any] | None = None,
                  harness: dict[str, Any] | None = None, *, test_module: str | None = None,
                  env: dict[str, str] | None = None, timeout: int = 1800) -> dict[str, Any]:
    """Run ``tb/<module>/test_<module>.py`` (or ``test_module`` in that directory) at the
    unit parameters ``overrides`` and the memory-path parameters ``harness``."""
    run_env = {"ASP_PARAMS": json.dumps(overrides or {}),
               "ASP_TB_PARAMS": json.dumps(harness or {}), **(env or {})}
    return cocotb_run.run(top=module, sources=sources(), test_module=test_module
                          or f"test_{module}", test_dir=TB_DIR / module, build_dir=build_dir,
                          include_dirs=[headers(build_dir, overrides, harness)],
                          env=run_env, timeout=timeout)
