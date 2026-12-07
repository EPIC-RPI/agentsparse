"""The functional check before a floorplanned link, on a small generated TAPA-shaped
kernel (tests/data/floorplan/gen.py, sim/: five behavioural ap_ctrl_hs tasks over three
SLRs, crossings of one SLR up, two up, two down and an intra-SLR FIFO, a kernel FSM, the
scalar to every task): simulated before and after `asp floorplan apply`, jobs started back
to back with the result stream stalled at random, and a second reset in the middle of a
job (every task, FIFO and relay station must come back clean: no word of the interrupted
job afterwards). Both designs give the words gen.sim_expected gives, the same words in the
same order; the rewritten one takes more cycles (its register stages and relay
stations)."""

import importlib.util
import json
from pathlib import Path

import pytest

from agentsparse.floorplan import apply as ap
from agentsparse.harness.lib import cocotb_run

DATA = Path(__file__).parent / "data" / "floorplan"
SIM = DATA / "sim"
_spec = importlib.util.spec_from_file_location("floorplan_gen", DATA / "gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
AVAILABLE, WHY = cocotb_run.available()


def _run(hdl: Path, build: Path, trace: Path) -> dict:
    srcs = [SIM / "lib.v", hdl / "sim_kernel.v", *sorted(hdl.glob("asp_fp_*.sv"))]
    r = cocotb_run.run(top="sim_kernel", sources=srcs, test_module="test_fp_sim",
                       test_dir=SIM, build_dir=build, properties=False,
                       env={"ASP_FP_TRACE": str(trace), "ASP_FP_SEED": "11",
                            "ASP_FP_STALL": "0.5"})
    assert r["ok"], r.get("error") or r.get("log_tail") or r
    return json.loads(trace.read_text())


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_the_rewrite_keeps_the_kernels_outputs(tmp_path):
    fp = json.loads((SIM / "floorplan.json").read_text())
    before = _run(SIM / "work" / "hdl", tmp_path / "b0", tmp_path / "before.json")
    for tree in ("slr", "task"):
        rep = ap.apply(SIM / "work", fp, tmp_path / f"work_{tree}", n_slrs=3,
                       cell="level0_i/ulp/sim_kernel/inst", reset_tree=tree)
        assert len(rep["relays"]) == 4 and rep["intra_fifos"]["1"] == ["b"]
        assert sorted(rep["ctrl_pipelined"]) == ["add_0", "dbl_0", "pad_0"]
        after = _run(tmp_path / f"work_{tree}" / "hdl", tmp_path / f"b_{tree}",
                     tmp_path / f"after_{tree}.json")
        # each run checked its words against gen.sim_expected itself (the bench's
        # assertions)
        assert before["words"] == after["words"] and before["words"], tree
        assert after["cycles"] > before["cycles"], tree


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_the_rewrite_with_half_slr_slots_keeps_the_kernels_outputs(tmp_path):
    """The same check over half-SLR slots (2026-11-28): a diagonal SLR0L -> SLR1R, a
    left-right crossing inside SLR1, three slots SLR0L -> SLR2R and SLR2R -> SLR0R, so relay
    stations of LEVEL 3 to 7; jobs back to back, the result stream stalled, a reset in the
    middle of a job, under both reset trees: the original's words."""
    fp = json.loads((SIM / "floorplan.json").read_text())
    slots = {"gen_0": "SLR0L", "dbl_0": "SLR1R", "pad_0": "SLR1L", "add_0": "SLR2R",
             "out_0": "SLR0R"}
    fp.update(slots="half", slot=slots, grid={"cols": 2, "rows": 6, "slrs": 3,
                                              "rows_per_slr": 2})
    before = _run(SIM / "work" / "hdl", tmp_path / "b0", tmp_path / "before.json")
    for tree in ("slr", "task"):
        rep = ap.apply(SIM / "work", fp, tmp_path / f"work_{tree}", n_slrs=3,
                       cell="level0_i/ulp/sim_kernel/inst", reset_tree=tree)
        levels = sorted(r["level"] for r in rep["relays"])
        assert levels[-1] == 7 and 3 in levels, levels
        assert "Relay stations up to LEVEL 7" in rep["checklist"]
        after = _run(tmp_path / f"work_{tree}" / "hdl", tmp_path / f"b_{tree}",
                     tmp_path / f"after_{tree}.json")
        assert before["words"] == after["words"] and before["words"], tree
