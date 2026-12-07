"""Hierarchical utilization: Vivado's `report_utilization -hierarchical` (written by the same
out-of-context run as the headline numbers) parsed per instance, recorded as metrics of the
top's children and as an artifact two levels deep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_flow

from agentsparse import results
from agentsparse.flow import regress, rtl
from agentsparse.hwtools import vivado

FIX = Path(__file__).parent / "fixtures" / "vivado"
HIER = FIX / "synth_utilization_hier.rpt"


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The flow tests' minimal rtl study."""
    return test_flow.study.__wrapped__(tmp_path, monkeypatch)


def test_parse_hierarchical_report():
    h = vivado.parse_utilization_hier(HIER.read_text())
    assert h["top"] == "mp_krnl" and h["total"]["lut"] == 1909 and h["total"]["uram"] == 1
    paths = [i["path"] for i in h["instances"]]
    assert paths[:4] == ["u_control", "u_control/u_counters", "u_control/u_csr",
                         "u_control/u_table"]
    assert "u_datapath/u_adapter/u_rsp_fifo" not in paths  # three levels down: dropped
    by = {i["path"]: i for i in h["instances"]}
    assert by["u_control"]["lut"] == 888 and by["u_control"]["ff"] == 1029
    assert by["u_control"]["own"]["lut"] == 2  # the "(u_control)" row
    assert by["u_unit1/u_prefetch"]["module"] == "asp_fifo"
    assert by["u_unit1/u_prefetch"]["vivado_module"] == "asp_fifo__parameterized1"
    assert by["u_datapath"]["lut_as_memory"] == 448 and by["u_datapath"]["bram_tiles"] == 0
    # the children of the top account for the total (own logic of the top is 0 here)
    assert sum(i["lut"] for i in h["instances"] if i["depth"] == 1) == h["total"]["lut"]
    deep = vivado.parse_utilization_hier(HIER.read_text(), max_depth=3)
    assert "u_datapath/u_adapter/u_rsp_fifo" in [i["path"] for i in deep["instances"]]
    assert vivado.parse_utilization_hier("no table here") is None


def test_metrics_and_artifact(tmp_path):
    stage = {"hierarchy": vivado.parse_utilization_hier(HIER.read_text())}
    m = rtl.hierarchy_metrics(stage)
    assert m["lut__u_control"] == (888, "count") and m["ff__u_unit0"] == (130, "count")
    assert m["uram__u_control"] == (1, "count")  # the top uses URAM, so it is broken down
    assert not any(k.startswith(("dsp__", "bram_tiles__")) for k in m)  # the top uses none
    assert not any("u_csr" in k for k in m)  # only the top's children become metrics
    path = rtl.write_hierarchy(stage, tmp_path / "h.json", tier="synth_fpga")
    doc = json.loads(path.read_text())
    assert doc["top"] == "mp_krnl" and doc["tier"] == "synth_fpga"
    ctl = next(i for i in doc["instances"] if i["path"] == "u_control")
    assert ctl["lut_share"] == round(888 / 1909, 4)
    assert rtl.hierarchy_metrics({}) == {} and rtl.write_hierarchy({}, tmp_path / "x", tier="t") \
        is None


def test_dotted_generate_names_become_metric_names():
    text = HIER.read_text().replace("u_unit0        ", "g_a.u_unit0   ")
    m = rtl.hierarchy_metrics({"hierarchy": vivado.parse_utilization_hier(text)})
    assert "lut__g_a_u_unit0" in m


def test_ooc_stage_carries_the_hierarchy(tmp_path, monkeypatch):
    from test_vivado import _fake_vivado  # the fake copies every synth_*.rpt fixture

    from agentsparse.hwtools import site as site_mod

    src = tmp_path / "unit.sv"
    src.write_text("module unit(input logic clk, output logic q); endmodule\n")
    _fake_vivado(tmp_path, monkeypatch)
    try:
        r = vivado.ooc([src], "unit", "clk", 300, workdir=tmp_path / "wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] and r["synth"]["hierarchy"]["top"] == "mp_krnl"
    assert r["synth"]["utilization"]["lut"] == 922  # the headline is the flat report's
    json.dumps(r)


def test_regress_records_children_and_writes_the_artifact(study, monkeypatch):
    root = study
    hier = vivado.parse_utilization_hier(HIER.read_text())
    stage = {"wns_ns": 0.5, "timed": True, "utilization": {"lut": 1909, "ff": 1784, "dsp": 0,
                                                            "bram_tiles": 0, "uram": 1},
             "hierarchy": hier}
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)

    def fake_run(srcs, top, incdirs, clk_mhz, workdir, **kw):
        Path(workdir).mkdir(parents=True, exist_ok=True)
        return {"ok": True, "synth": stage, "impl": None, "part": "xcfake", "clk_mhz": 300.0,
                "timing": "met", "timing_met": True}

    monkeypatch.setattr(rtl, "vivado_run", fake_run)
    out = regress.Run(root, echo=None, only=["mirror", "synth_fpga"]).run()
    assert out["ok"], out["steps"]
    rec = [r for r in results.load(root) if r["tier"] == "synth_fpga"][-1]
    assert rec["metrics"]["lut"]["value"] == 1909
    assert rec["metrics"]["lut__u_datapath"] == {"value": 736, "unit": "count"}
    art = [a for a in rec["artifacts"] if a.endswith("hierarchy_synth.json")]
    assert art and json.loads((root / art[0]).read_text())["instances"][0]["path"] == "u_control"
