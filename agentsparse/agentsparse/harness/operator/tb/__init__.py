"""Module testbenches of the operator harness: ``tb/<module>/test_<module>.py``, one per
module with a golden function, run by :func:`run_module_tb`. A module with a property file
of its own (``harness/operator/fv``) runs with it bound as live assertions
(:func:`harness_props`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path import kernel as mp_kernel

from ..kernel import RTL_DIR
from ..model import config

TB_DIR = Path(__file__).parent
GEN_DIR = RTL_DIR / "gen"
DEPS = {  # module -> other sources it instantiates
    "op_feed": ["mp_passthrough"],
    "op_control": ["op_csr", "op_active", "op_counters", "mp_counters"],
    "op_dense_small": ["op_ds_fetch", "op_ds_mac"],
    "op_checksum": ["mp_checksum"],
}
MODULES = ("op_csr", "op_active", "op_checksum",
           "op_control", "op_feed", "op_out_gate", "op_unit_select",
           "op_passthrough", "op_ds_fetch", "op_ds_mac", "op_dense_small", "op_soft_reset",
           "op_rd_probe", "op_eng_sr_gate", "op_wr_sr_gate")


HARNESS_FV = Path(__file__).resolve().parents[1] / "fv"  # the shell's own property files
# The sequencer's property files are formal only: Verilator -Wall rejects them (each
# defines a checker module named apart from its file, op_seq_compare_props compares an
# 8-bit count with a 32-bit one), and the sequencer is frozen (since 2026-11-24), so its
# unit benches bind none of them; a proof of them is asp prove --harness operator.
FORMAL_ONLY = ("op_seq", "op_cfg_hash")


def harness_props(sources: list[Path]) -> list[Path]:
    """The property files of the harness's own modules (``harness/operator/fv``: the
    operator shell's modules and the read adapter) whose module ``sources`` define, with
    the ready-made checkers they use: what a module testbench of one of those modules
    binds as live assertions (this runner and the memory-path one), as a study's module
    bench binds the study's (:func:`agentsparse.verify.prove.sim_sources`). Empty when none
    applies. A kernel simulation binds its own set (``kernel.sim_props``). Kept out of
    ``lib/cocotb_run.py``, whose bytes are part of every library mutation record's
    identity."""
    from agentsparse.verify import prove

    have = prove._defined([Path(s) for s in sources])
    props = [p for p in sorted(HARNESS_FV.glob(f"*{prove.SUFFIX}"))
             if p.name[: -len(prove.SUFFIX)] in have
             and not p.name.startswith(FORMAL_ONLY)]
    return [*prove.checkers(), *props] if props else []


def _source(name: str) -> Path:
    if name.startswith("mp_"):
        return mp_kernel.RTL_DIR / f"{name}.sv"
    return RTL_DIR / f"{name}.sv"


def run_module_tb(module: str, build_dir: str | Path,
                  overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run ``tb/<module>/`` against the module and what it instantiates."""
    inc = Path(build_dir) / "gen" if overrides else GEN_DIR
    if overrides:
        config.emit(inc, overrides)
    sources = lib.with_library([_source(d) for d in DEPS.get(module, [])] + [_source(module)])
    sources += harness_props(sources)
    return cocotb_run.run(top=module, sources=sources, test_module=f"test_{module}",
                          test_dir=TB_DIR / module, build_dir=build_dir, include_dirs=[inc],
                          env={"ASP_TB_OP_PARAMS": json.dumps(overrides or {})})
