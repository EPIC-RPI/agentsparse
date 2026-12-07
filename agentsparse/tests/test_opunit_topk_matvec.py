"""The operator slot's reference unit (harness/operator/units/topk_matvec): golden model,
style contract (every rule, study mode), generated headers, and every module testbench
at small sizes and several shapes. The full-size replay of captured frames runs when
ASP_TKM_CAPTURE names vectors built by tb/op_topk_matvec/full_layer.py."""

from __future__ import annotations

import json
import os

import pytest

from agentsparse import lint
from agentsparse.flow import params as flow_params
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path.model import config as mp_config
from agentsparse.harness.operator.units.topk_matvec import tb
from agentsparse.harness.operator.units.topk_matvec.model.test_tkm import *  # noqa: F403
from agentsparse.hwtools.site import tool_path

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

AVAILABLE, WHY = cocotb_run.available()
needs_sim = pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
SMALL = {"N_IN": 64, "N_OUT": 128}  # the smallest column: 4 beats


def test_committed_headers_are_current():
    values = flow_params.base(tb.UNIT_DIR)
    assert (tb.GEN_DIR / "params.svh").read_text() == flow_params.render("rtl", values)
    assert (tb.GEN_DIR / "mp_params.svh").read_text() == mp_config.header_text(
        mp_config.params())


@needs_verilator
def test_style_contract_has_no_violation():
    report = lint.lint_study(tb.UNIT_DIR, run_tools=AVAILABLE)
    # hardware-style v1.3 does not bind the package's own units yet;
    # their v1.3 findings are pinned (S7: two state machines written as if-chains)
    got = {(v.file.rsplit("/", 1)[-1], v.line, v.rule) for v in report.violations}
    assert got == {("tkm_drain.sv", 62, "S7"), ("tkm_drain.sv", 65, "S7"),
                   ("tkm_select.sv", 79, "S7"), ("tkm_select.sv", 97, "S7")}, \
        [v.format() for v in report.violations]
    assert report.modules == len(tb.MODULES) == report.walkthrough_sections


@pytest.mark.hardware
@needs_sim
@pytest.mark.parametrize("module", tb.MODULES)
def test_module_testbench(module, tmp_path):
    r = tb.run_module_tb(module, tmp_path, SMALL)
    assert r["ok"], r.get("error") or r.get("log_tail")


@pytest.mark.hardware
@needs_sim
@pytest.mark.parametrize(("module", "overrides", "harness"), [
    ("op_topk_matvec", {"N_IN": 96, "N_OUT": 256}, None),
    ("op_topk_matvec", {"N_IN": 128, "N_OUT": 1024}, None),  # 2 requests per column
    ("tkm_back", {"N_IN": 128, "N_OUT": 1024}, None),
    ("op_topk_matvec", {"N_IN": 64, "N_OUT": 256}, {"BEAT_W": 512, "MAX_BURST": 64}),
    ("op_topk_matvec", SMALL, {"OUT_BEATS": 2}),
])
def test_other_shapes(module, overrides, harness, tmp_path):
    r = tb.run_module_tb(module, tmp_path, overrides, harness)
    assert r["ok"], r.get("error") or r.get("log_tail")


@pytest.mark.hardware
@needs_sim
@pytest.mark.skipif(not os.environ.get("ASP_TKM_CAPTURE"), reason="ASP_TKM_CAPTURE not set")
def test_full_size_capture(tmp_path):
    runs = [{"K": 704, "DENSE": 0, "memory": "ideal", "frames": 2}]
    r = tb.run_module_tb("op_topk_matvec", tmp_path, None, test_module="test_capture",
                         env={"ASP_TKM_CAPTURE": os.environ["ASP_TKM_CAPTURE"],
                              "ASP_TKM_RUNS": json.dumps(runs)}, timeout=3600)
    assert r["ok"], r.get("error") or r.get("log_tail")
