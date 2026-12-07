"""Module testbenches of the memory-path harness: ``tb/<module>/test_<module>.py``, one per
module with a golden function, run by :func:`run_module_tb`. The read adapter runs with its
property file bound as live assertions (``harness/operator/fv/mp_rd_adapter_props.sv``,
:func:`agentsparse.harness.operator.tb.harness_props`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run

from ..kernel import RTL_DIR
from ..model import config

TB_DIR = Path(__file__).parent
GEN_DIR = RTL_DIR / "gen"
# module -> other sources it instantiates
DEPS = {
    "mp_rd_adapter": ["asp_fifo"],
    "mp_drain": ["asp_fifo"],
    "mp_index_gather": ["asp_fifo", "mp_index_prefetch", "asp_width"],
    "mp_index_prefetch": ["asp_fifo"],
    "mp_passthrough": ["asp_width"],
    "mp_dup": ["asp_width"],
    "mp_zip2": ["asp_fifo", "mp_zip_issue"],
    "mp_control": ["mp_csr", "mp_counters", "asp_ram_sdp"],
}
MODULES = ("mp_passthrough", "mp_index_prefetch", "mp_index_gather", "mp_rd_adapter",
           "mp_drain", "mp_checksum", "mp_counters", "mp_consumer", "mp_csr", "mp_control",
           "mp_unit_select", "mp_zip_issue", "mp_zip2", "mp_dup")
# SV parameters a testbench overrides (``module_params`` of run_module_tb replaces them)
MODULE_PARAMS = {"mp_unit_select": {"N_UNITS": 3}, "mp_zip_issue": {"S": 4}}


def _source(name: str) -> Path:
    return lib.SOURCES[name] if name in lib.SOURCES else RTL_DIR / f"{name}.sv"


def run_module_tb(module: str, build_dir: str | Path,
                  overrides: dict[str, Any] | None = None,
                  module_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run ``tb/<module>/`` against the module (and its dependencies). With overrides, the
    header is generated into the build directory instead of using the committed one."""
    inc = GEN_DIR
    if overrides:
        inc = config.emit(Path(build_dir) / "gen", overrides).parent
    sources = [_source(d) for d in DEPS.get(module, [])] + [_source(module)]
    # the memory-path runner depends on the operator's here (only for the shell's own
    # property files, harness/operator/fv, where the read adapter's is kept)
    from agentsparse.harness.operator.tb import harness_props

    sources += harness_props(sources)
    mparams = MODULE_PARAMS.get(module, {}) if module_params is None else module_params
    return cocotb_run.run(top=module, sources=sources, test_module=f"test_{module}",
                          test_dir=TB_DIR / module, build_dir=build_dir, include_dirs=[inc],
                          parameters=mparams,
                          env={"ASP_TB_PARAMS": json.dumps(overrides or {}),
                               "ASP_TB_MODULE_PARAMS": json.dumps(mparams)})
