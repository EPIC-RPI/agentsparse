"""Module testbenches of the sequencer (``rtl/op_seq*.sv``, ``rtl/op_cfg_hash.sv``):
``tb/<module>/test_<module>.py``, run by :func:`run_seq_tb` at a parameter point (module
parameters as ``-G`` overrides, the bench's view of them in ``ASP_TB_SEQ``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run

from ..kernel import RTL_DIR

TB_DIR = Path(__file__).parent
GEN_DIR = RTL_DIR / "gen"
INNER = ("op_seq_regs", "op_seq_fetch", "op_seq_step", "op_seq_tokens", "op_seq_walk",
         "op_seq_compare", "op_seq_shadow", "op_seq_issue", "op_seq_ahead", "op_seq_arb",
         "op_seq_wait",
         "op_seq_bus", "op_seq_trace")
MODULES = ("op_seq", "op_seq_bus", "op_seq_hostgate", "op_seq_regs", "op_seq_wait",
           "op_seq_walk", "op_seq_tokens", "op_cfg_hash", "op_seq_xbar")
# the sequencer's modules in dependency order (the kernel's sources with --sequencer)
RTL = ("op_seq_hostgate", "op_seq_xbar", *INNER, "op_seq", "op_cfg_hash")
DEPS = {"op_seq": list(INNER), "op_seq_compare": ["op_seq_walk"],
        "op_seq_hostpath": ["op_seq_hostgate", "op_seq_xbar", "op_seq_regs"]}
# composed proofs: the wrapper module is defined in its property file (fv/<name>_props.sv),
# only the modules it joins are design sources
COMPOSED = ("op_seq_hostpath",)


def sources(module: str) -> list[Path]:
    """``module`` and what it instantiates (library cells first)."""
    mods = (*DEPS.get(module, []), *(() if module in COMPOSED else (module,)))
    own = [RTL_DIR / f"{m}.sv" for m in mods]
    return lib.with_library(own)


def run_seq_tb(module: str, build_dir: str | Path, parameters: dict[str, Any] | None = None,
               test_module: str | None = None) -> dict[str, Any]:
    """Run ``tb/<module>/`` against the module at ``parameters``."""
    p = dict(parameters or {})
    srcs = sources(module)
    return cocotb_run.run(top=module, sources=srcs, test_module=test_module or f"test_{module}",
                          test_dir=TB_DIR / module, build_dir=build_dir,
                          include_dirs=[GEN_DIR, *lib.include_dirs(srcs)],
                          parameters={k: v for k, v in p.items() if not k.startswith("SEQ_")}
                          or None, env={"ASP_TB_SEQ": json.dumps(p)})
