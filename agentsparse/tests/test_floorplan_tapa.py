"""The functional check of `asp floorplan apply` against TAPA's own code: two small kernels
written for these tests (tests/data/floorplan/tapa_real: kernel_rtl.cpp with the custom-RTL
unit fp_unit.v, ap_ready combinational on ap_start; kernel_async.cpp with TAPA's
async_mmap adapter), compiled by the real `tapa` with Vitis HLS (build.py, a host slot),
so the simulation holds TAPA's generated top, kernel FSM, control_s_axi, fifo, relay
station and async_mmap and HLS's task RTL. A hand-written floorplan puts the unit two SLRs
from its memory task and a neighbour one SLR away. Each kernel is simulated in Verilator
before apply and after it with each reset tree, through four scenarios
(tapa_real/test_fp_tapa.py: power-up reset then a late start over AXI-lite; a start as the
first access after release; back-to-back jobs by host writes and by auto-restart; a reset
in the middle of a job); output words, the AXI read and write addresses and the starts
each task accepted must equal the original's.

The compiled work directories carry Vitis HLS's headers and are never committed: build
them into scratch and set ASP_FP_TAPA_WORK to that directory (the test is skipped
otherwise)::

    python tests/data/floorplan/tapa_real/build.py <scratch>/tapa_real
    ASP_FP_TAPA_WORK=<scratch>/tapa_real python -m pytest tests/test_floorplan_tapa.py
"""

import json
import os
from pathlib import Path

import pytest

from agentsparse.floorplan import apply as ap
from agentsparse.harness.lib import cocotb_run

BENCH = Path(__file__).parent / "data" / "floorplan" / "tapa_real"
WORK = Path(os.environ["ASP_FP_TAPA_WORK"]) if os.environ.get("ASP_FP_TAPA_WORK") else None
AVAILABLE, WHY = cocotb_run.available()
READY = WORK is not None and all((WORK / d / "graph.json").is_file() for d in ("rtl", "async"))
# HLS's task RTL holds `#0` initial blocks and lint findings of its own
VERILATOR_ARGS = "--no-timing -Wno-fatal -Wno-lint -Wno-style"
pytestmark = [
    pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}"),
    pytest.mark.skipif(not READY, reason="needs the TAPA work directories built with Vitis "
                       "HLS (tests/data/floorplan/tapa_real/build.py; ASP_FP_TAPA_WORK)")]


def _sim(hdl: Path, design: str, build: Path) -> dict:
    srcs = [p for p in sorted(hdl.glob("*.v")) if not (design == "rtl" and p.name == "FpUnit.v")]
    srcs += sorted(hdl.glob("*.sv"))
    if design == "rtl":
        srcs.append(BENCH / "fp_unit.v")
    trace = build / "trace.json"
    r = cocotb_run.run(top="FpTop", sources=srcs, test_module="test_fp_tapa", test_dir=BENCH,
                       build_dir=build, properties=False, timeout=3600,
                       env={"ASP_FP_TRACE": str(trace), "EXTRA_ARGS": VERILATOR_ARGS})
    assert r["ok"], r.get("error") or r.get("log_tail") or r
    return json.loads(trace.read_text())


@pytest.fixture(scope="module")
def originals(tmp_path_factory):
    return {d: _sim(WORK / d / "hdl", d, tmp_path_factory.mktemp(f"orig_{d}"))
            for d in ("rtl", "async")}


@pytest.mark.parametrize("design", ["rtl", "async"])
@pytest.mark.parametrize("tree", ["slr", "task"])
def test_the_rewrite_keeps_what_tapas_kernel_does(design, tree, originals, tmp_path):
    fp = json.loads((BENCH / "floorplan.json").read_text())
    out = tmp_path / "work"
    rep = ap.apply(WORK / design, fp, out, n_slrs=3, cell="level0_i/ulp/FpTop/inst",
                   reset_tree=tree, ctrl_hs=("FpUnit",) if design == "rtl" else ())
    assert rep["reset_tree"] == tree and len(rep["relays"]) == 4
    after = _sim(out / "hdl", design, tmp_path / "sim")
    before = originals[design]
    for s in ("s1", "s2", "s3", "s4"):
        for field in ("words", "ar", "aw", "starts"):
            assert after[s][field] == before[s][field], (s, field)
    assert after["s3"]["auto_jobs"] == before["s3"]["auto_jobs"]
