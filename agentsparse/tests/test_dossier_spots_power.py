"""The dossier reads a landing-spot projection as its band ("inconclusive" when it says so,
provisional, with the spot's harness-difference checklist beside it), never as the nominal
alone; power rows state their activity source and coverage, gate-level preferred."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from agentsparse import dossier, project, results
from agentsparse.dossier.doc import Table
from agentsparse.project import landing

FIXTURE = Path(__file__).parent / "fixtures" / "dossier" / "study"

def _q(text: str, n: int) -> str:
    """Question ``n``'s section of the audit (status, evidence bullets, author's statement)
    on one line, bullets joined by "; "."""
    sec = text.split(f"\n### Q{n}. ", 1)[1]
    sec = re.split(r"\n#{2,3} ", sec, maxsplit=1)[0]
    return "; ".join(ln[2:] if ln.startswith("- ") else ln
                     for ln in sec.splitlines() if ln.strip())



@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def study(tmp_path):
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    path = dst / "results" / "records.jsonl"
    keep = [line for line in path.read_text().splitlines()
            if json.loads(line)["link"] != "projection"]
    path.write_text("\n".join(keep) + "\n")
    return dst


def _traffic(study, cand, base):
    for role, (req, bpr) in (("candidate", cand), ("baseline", base)):
        results.append(study, results.record(
            study, link="behaviour", tier="model", role=role, params={"BLOCK": 8, "N": 4096},
            metrics={"requests": req, "beats_per_request": bpr,
                     "preamble_cycles": (0.0, "cycles")}))


def _spot(study, spot, **settings):
    projs, skipped = project.run("request_pricing", results.load(study), dest=study,
                                 tier="model", where={"BLOCK": 8},
                                 settings={"spot": spot, **settings})
    assert not skipped and projs
    return projs[0].records[0]


def test_an_inconclusive_spot_projection_is_quoted_as_its_band(study):
    _traffic(study, cand=(3000, 2.0), base=(1000, 16.0))
    cand = _spot(study, "nvidia_tma_h100", op_bytes=64, base_op_bytes=16384)
    band = landing.band(cand, "speedup")
    assert band.verdict == "inconclusive"
    doc = dossier.build(study, lint=False).audit
    text = dossier.markdown(doc)
    proj = text.split("## 5. Projection")[1].split("## 6.")[0]
    assert "at landing spot `nvidia_tma_h100`" in proj
    assert "**PROVISIONAL.**" in proj and "inconclusive" in proj
    # the speedup cell is the band, the nominal never stands alone
    tables = [b for b in doc.blocks if isinstance(b, Table)]
    spot_table = next(t for t in tables if any(h.startswith("speedup") for h in t.header))
    col = next(i for i, h in enumerate(spot_table.header) if h.startswith("speedup"))
    cell = next(r[col] for r in spot_table.rows if r[col])
    assert cell.startswith("INCONCLUSIVE (")
    assert not any(h.startswith(("speedup_low", "speedup_high")) for h in spot_table.header)
    # the harness-difference checklist sits beside it, from landing.checklist_markdown
    checklist = next(t for t in tables if t.header[:2] == ["#", "Topic"])
    spot = landing.get("nvidia_tma_h100")
    assert len(checklist.rows) == len(spot.differences)
    assert checklist.rows[0][1] == spot.differences[0].topic
    # the spot's assumptions, in place of the model's harness profile
    for line in landing.assumptions(spot)[:2]:
        assert line.split("`")[0] in proj
    # the verdict quotes the band too
    verdict = text.split("## 1. Questions in full")[1].split("## 2.")[0]
    assert "INCONCLUSIVE (" in verdict and "at spot `nvidia_tma_h100` (**provisional**)" in \
        verdict


def test_a_conclusive_spot_band_reads_nominal_and_band(study):
    _traffic(study, cand=(1000, 16.0), base=(4000, 16.0))
    cand = _spot(study, "hbm3_controller")
    b = landing.band(cand, "speedup")
    assert b.verdict == "faster" and b.low < b.nominal < b.high or b.low == b.high
    text = dossier.markdown(dossier.build(study, lint=False).audit)
    proj = text.split("## 5. Projection")[1].split("## 6.")[0]
    assert "**PROVISIONAL.**" in proj
    nominal = dossier.report.fmt(b.nominal)
    assert f"{nominal} ({dossier.report.fmt(b.low)} .. {dossier.report.fmt(b.high)})" in proj


def test_the_reference_spot_is_not_called_provisional(study):
    _traffic(study, cand=(1000, 16.0), base=(4000, 16.0))
    _spot(study, "u280_hbm_port")
    text = dossier.markdown(dossier.build(study, lint=False).audit)
    proj = text.split("## 5. Projection")[1].split("## 6.")[0]
    assert "measured reference spot" in proj and "PROVISIONAL" not in proj.split(
        "Harness differences")[0]


def _power(study, workload, value, cov=None, role="candidate"):
    m = {"power_dyn_w": (value, "W")}
    if cov is not None:
        m["activity_coverage"] = (cov, "fraction")
    results.append(study, results.record(
        study, link="cost", tier="route_asic", role=role, workload=workload,
        params={"BLOCK": 1, "N": 4096, "corner": "tt", "clk_mhz": 300}, metrics=m,
        estimated=True))


def test_power_rows_state_their_activity_and_gate_level_is_preferred(study):
    for role, scale in (("candidate", 1.0), ("baseline", 2.0)):
        _power(study, "default-activity", 5.0e-3 * scale, role=role)
        _power(study, "rtl:tb/x", 4.0e-3 * scale, 0.95, role=role)
        _power(study, "gate:tb/x", 3.0e-3 * scale, 1.0, role=role)
    doc = dossier.build(study, lint=False).audit
    text = dossier.markdown(doc)
    tables = [b for b in doc.blocks if isinstance(b, Table)]
    t = next(t for t in tables if "activity" in t.header)
    col = t.header.index("activity")
    acts = {r[col] for r in t.rows}
    assert "gate-level simulation, vectors `tb/x`, coverage 1.00" in acts
    assert "RTL simulation, vectors `tb/x`, coverage 0.95" in acts
    assert "default activity (not simulated)" in acts
    verdict = text.split("## 1. Questions in full")[1].split("## 2.")[0]
    q6 = _q(verdict, 6)
    assert "gate-level activity" in q6 and "0.003" in q6 and "0.005" not in q6
    assert "candidate ÷ baseline ×0.5" in q6 or "×0.50" in q6 or "0.5" in q6


def test_fixture_power_rows_state_default_activity_and_unstated_is_refused(tmp_path):
    text = dossier.markdown(dossier.build(FIXTURE, lint=False).audit)
    assert "default activity (not simulated)" in text
    assert "activity source not stated" not in text
    bad = results.record(FIXTURE, link="cost", tier="route_fpga",
                         params={"BLOCK": 1, "N": 4096, "clk_mhz": 300.0},
                         metrics={"power_dyn_w": (0.031, "W")})
    with pytest.raises(results.RecordError, match="power without an activity source"):
        results.append(tmp_path / "records.jsonl", bad)
