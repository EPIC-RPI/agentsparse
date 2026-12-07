"""Module testbenches of the stream harness: ``tb/<module>/test_<module>.py``, one per
module with a golden function, run by :func:`run_module_tb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path import kernel as mp_kernel
from agentsparse.harness.memory_path.model import config as mp_config

from ..kernel import RTL_DIR
from ..model import config

TB_DIR = Path(__file__).parent
GEN_DIR = RTL_DIR / "gen"
DEPS = {  # module -> other sources it instantiates
    "st_passthrough": ["asp_width", "asp_fifo"],
    "st_mp_feed": ["asp_width", "mp_passthrough", "st_source", "st_frames"],
    "st_frames": ["asp_width"],
}
MODULES = ("st_passthrough", "st_rle", "st_counters", "st_checksum", "st_mp_feed",
           "st_source", "st_frames", "st_axil_rd")
MP_DRIVEN = ("st_mp_feed", "st_source", "st_frames", "st_axil_rd")  # memory-path drivers


def _source(name: str) -> Path:
    if name in lib.SOURCES:
        return lib.SOURCES[name]
    if name.startswith("mp_"):
        return mp_kernel.RTL_DIR / f"{name}.sv"
    return RTL_DIR / f"{name}.sv"


def run_module_tb(module: str, build_dir: str | Path,
                  overrides: dict[str, Any] | None = None,
                  mp_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run ``tb/<module>/`` against the module (and its dependencies). With overrides, the
    headers are generated into the build directory instead of using the committed ones."""
    inc = config.emit(Path(build_dir) / "gen", overrides).parent if overrides else GEN_DIR
    mp_inc = (mp_config.emit(Path(build_dir) / "mp_gen", mp_overrides).parent if mp_overrides
              else mp_kernel.RTL_DIR / "gen")
    sources = [_source(d) for d in DEPS.get(module, [])] + [_source(module)]
    return cocotb_run.run(top=module, sources=sources, test_module=f"test_{module}",
                          test_dir=TB_DIR / module, build_dir=build_dir,
                          include_dirs=[inc, mp_inc],
                          env={"ASP_TB_ST_PARAMS": json.dumps(overrides or {}),
                               # the memory-path drivers read ASP_TB_PARAMS
                               "ASP_TB_PARAMS": json.dumps(
                                   (mp_overrides if module in MP_DRIVEN else overrides)
                                   or {})})
