"""Module testbenches of the mem-ctrl harness: ``tb/<module>/test_<module>.py``, one per
module with a golden function, run by :func:`run_module_tb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run

from ..model import config
from ..sim.run import RTL_DIR

TB_DIR = Path(__file__).parent
GEN_DIR = RTL_DIR / "gen"
DEPS = {  # module -> other sources it instantiates
    "mc_bank": ["mc_timer"],
    "mc_chan": ["mc_timer"],
    "mc_pick_oldest": ["mc_first_set"],
    "mc_policy": ["mc_first_set", "mc_pick_oldest"],
    "mc_sched": ["mc_first_set", "mc_pick_oldest"],
    "mc_rd_track": ["asp_fifo"],
    "mc_return": ["asp_fifo", "asp_ram_sdp"],
    "mc_port": ["asp_fifo"],
}
MODULES = ("mc_timer", "mc_first_set", "mc_addr_map", "mc_pick_oldest", "mc_bank", "mc_chan",
           "mc_queue", "mc_hits", "mc_policy", "mc_sched", "mc_refresh", "mc_cmd", "mc_split",
           "mc_req_pass", "mc_req_dedup", "mc_rd_track", "mc_rd_pass", "mc_rd_mask",
           "mc_return", "mc_counters", "mc_port")
# SV parameters a testbench sets by default
MODULE_PARAMS = {"mc_timer": {"N": 5}, "mc_bank": {"B": 3}, "mc_first_set": {"N": 32}}


def _source(name: str) -> Path:
    return lib.SOURCES[name] if name in lib.SOURCES else RTL_DIR / f"{name}.sv"


def run_module_tb(module: str, build_dir: str | Path,
                  overrides: dict[str, Any] | None = None,
                  module_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run ``tb/<module>/`` against the module and what it instantiates. With overrides
    the headers are generated into the build directory instead of the committed ones."""
    inc = config.emit(Path(build_dir) / "gen", overrides).parent if overrides else GEN_DIR
    mparams = MODULE_PARAMS.get(module, {}) if module_params is None else module_params
    # the library sources the module uses (a vendored cell and its packages) come too
    sources = lib.with_library([_source(d) for d in DEPS.get(module, [])] + [_source(module)])
    return cocotb_run.run(top=module, sources=sources, test_module=f"test_{module}",
                          test_dir=TB_DIR / module, build_dir=build_dir, include_dirs=[inc],
                          parameters=mparams,
                          env={"ASP_TB_PARAMS": json.dumps(overrides or {}),
                               "ASP_TB_MODULE_PARAMS": json.dumps(mparams)})
