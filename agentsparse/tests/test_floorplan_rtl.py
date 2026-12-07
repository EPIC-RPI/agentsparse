"""The floorplan's helper modules (agentsparse/floorplan/rtl): each simulated against its
golden model (agentsparse/floorplan/model) by its own cocotb bench, and the three files
clean under the house style (asp lint's checks, with the tools where present). Their
golden models are checked here against hand-written sequences."""

import json

import pytest

from agentsparse.floorplan import RTL_DIR, SOURCES, TB_DIR
from agentsparse.floorplan.model.asp_fp_ctrl_local import ctrl_local
from agentsparse.floorplan.model.asp_fp_reg_stage import reg_stage
from agentsparse.floorplan.model.asp_fp_rst_stage import rst_stage
from agentsparse.harness.lib import cocotb_run
from agentsparse.lint import core
from agentsparse.lint.tools import verible_status

AVAILABLE, WHY = cocotb_run.available()
POINTS = [("asp_fp_reg_stage", {"WIDTH": 1}), ("asp_fp_reg_stage", {"WIDTH": 37}),
          ("asp_fp_rst_stage", {}), ("asp_fp_ctrl_local", {})]


def test_golden_models_on_hand_written_sequences():
    assert reg_stage([5, 6, 7]) == [None, 5, 6]
    assert rst_stage([0, 1, 1, 0]) == [None, 0, 1, 1]
    # reset, start, accept two cycles later, done two cycles after that, start released
    rst = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    go = [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    acc = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    done = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    out = ctrl_local(rst, go, acc, done)
    assert out[0] is None
    assert [o[0] for o in out[1:]] == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]  # START in cycles 2, 3
    assert [o[1] for o in out[1:]] == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]  # the pulse: cycle 6
    # accept and done in one cycle end the job at once; a held start starts no second job
    out = ctrl_local([0, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1], [0, 0, 1, 0, 0, 0, 0],
                     [0, 0, 1, 0, 0, 0, 0])
    assert [o[0] for o in out[1:]] == [0, 1, 0, 0, 0, 0]
    assert [o[1] for o in out[1:]] == [0, 0, 1, 0, 0, 0]


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
@pytest.mark.parametrize(("top", "params"), POINTS,
                         ids=[f"{t}-{p.get('WIDTH', '')}" for t, p in POINTS])
def test_helper_module_matches_its_golden_model(top, params, tmp_path):
    r = cocotb_run.run(top=top, sources=[SOURCES[top]], test_module=f"test_{top}",
                       test_dir=TB_DIR / top, build_dir=tmp_path, parameters=params,
                       env={"ASP_TB_PARAMS": json.dumps(params)})
    assert r["ok"], r.get("error") or r.get("log_tail") or r


@pytest.mark.eda  # lint builds Verilator's tree even without the formatter
def test_helper_modules_follow_the_house_style():
    report = core.lint_files([str(RTL_DIR)], run_tools=False)
    assert report.ok, [v.format() for v in report.violations]
    assert not [n for n in report.notes if "deprecated" in n], report.notes
    assert sorted(p.stem for p in RTL_DIR.glob("*.sv")) == sorted(SOURCES)


@pytest.mark.skipif(not verible_status()["ok"], reason="verible not installed")
def test_helper_modules_follow_the_house_style_with_the_tools():
    report = core.lint_files([str(RTL_DIR)], run_tools=True)
    assert report.ok, [v.format() for v in report.violations]
