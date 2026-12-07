"""Landing spots (``asp project request_pricing --spot``): the spot files, the reference spot
reproducing request_pricing, range propagation into bands, inconclusive bands, the band
carried through end_to_end_share, the checklist hook, the CLI and the generated docs."""

import itertools
import json
import shutil
from pathlib import Path

import pytest

from agentsparse import cli, project, results
from agentsparse.estimators.hbm_pricing import PROFILES
from agentsparse.project import landing

FIXTURE = Path(__file__).parent / "fixtures" / "dossier" / "study"
DOCS = Path(__file__).resolve().parents[1] / "docs" / "landing-spots"
PROVISIONAL = ["cxl_type3_expander", "ddr5_controller", "hbm2_controller_u280",
               "hbm3_controller", "intel_dsa_v1", "nvidia_tma_h100"]


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def study(tmp_path):
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst)
    path = dst / "results" / "records.jsonl"
    keep = [line for line in path.read_text().splitlines()
            if json.loads(line)["link"] != "projection"]
    path.write_text("\n".join(keep) + "\n")
    return dst


def _traffic(study, cand=(4224, 16.0, 5761.3), base=(22528, 16.0, 2.0)):
    """A model-tier candidate/baseline pair shaped like a top-k study's K=1056 down_proj
    traffic (record 20261120T054751-8c7f6e and its dense baseline)."""
    for role, (req, bpr, pre) in (("candidate", cand), ("baseline", base)):
        results.append(study, results.record(
            study, link="behaviour", tier="model", role=role, params={"BLOCK": 8, "N": 4096},
            metrics={"requests": req, "beats_per_request": bpr,
                     "preamble_cycles": (pre, "cycles")}))


# --- the spot files ---------------------------------------------------------------------


def test_every_spot_loads_and_cites():
    assert landing.available() == sorted(PROVISIONAL + ["u280_hbm_port"])
    for spot in landing.all_spots():
        assert spot.provisional == (spot.name != "u280_hbm_port")
        assert spot.differences, f"{spot.name} has no harness-difference checklist"
        for c in spot.coefficients.values():
            assert c.status in landing.STATUSES
            assert "§" in c.source and ".md" in c.source or spot.name == "u280_hbm_port"
            if c.status == "unknown":
                assert c.ranged and c.range
            if c.ranged:
                assert c.low <= c.value <= c.high and c.range.strip()
        for d in spot.differences:
            assert "§" in d.source or ".py" in d.source


def test_reference_spot_is_the_calibrated_profile():
    ref = landing.get("u280_hbm_port")
    prof = PROFILES["axi3_hbm_pc_256"]
    c = ref.nominal()
    assert not ref.ranged() and ref.status == "reference"
    assert c["clock_mhz"] == prof["clock_mhz"]
    assert c["latency"] == prof["latency_cycles"] and ref.unit_of("latency") == "cycles"
    assert c["in_flight"] == prof["in_flight_cap"] == prof["in_flight_default"]
    assert c["residual"] == prof["residual"]
    assert c["bandwidth"] == prof["beat_bytes"] and ref.unit_of("bandwidth") == "B/cycle"
    assert c["request_bytes"] == prof["beat_bytes"] * prof["max_burst_beats"]


@pytest.mark.parametrize("bad, match", [
    ({"status": "unknown"}, "only with a range"),
    ({"low": 1, "high": 3}, "range"),
    ({"unit": "furlong"}, "unit"),
    ({"source": "trust me"}, "§"),
    ({"low": 5, "high": 9, "range": "x"}, "low <= value"),
])
def test_malformed_coefficients_are_refused(tmp_path, bad, match):
    text = (landing.SPOT_DIR / "hbm2_controller_u280.toml").read_text()
    coeff = {"value": 2, "unit": "ns", "status": "documented", "source": "x.md §1", **bad}
    # replace the latency coefficient wholesale
    start = text.index("[coefficients.latency]")
    end = text.index("[coefficients.in_flight]")
    path = tmp_path / "hbm2_controller_u280.toml"
    path.write_text(text[:start] + "[coefficients.latency]\n" + "\n".join(
        f"{k} = {json.dumps(v)}" for k, v in coeff.items()) + "\n\n" + text[end:])
    with pytest.raises(landing.SpotError, match=match):
        landing.load_file(path)


def test_spot_references_and_overrides():
    assert landing.parse_ref("hbm3_controller[latency=120, in_flight=32]") == (
        "hbm3_controller", {"latency": 120.0, "in_flight": 32.0})
    s = landing.get("hbm3_controller[latency=120]")
    assert s.coefficients["latency"].value == 120 and not s.coefficients["latency"].ranged
    assert s.coefficients["latency"].stated and s.ref == "hbm3_controller[latency=120]"
    with pytest.raises(landing.SpotError, match="no coefficient"):
        landing.get("hbm3_controller[nope=1]")
    with pytest.raises(landing.SpotError, match="unknown landing spot"):
        landing.get("nowhere")


# --- the reference spot reproduces request_pricing ----------------------------------------


@pytest.mark.parametrize("v", [
    {"requests": 4224, "beats_per_request": 16.0, "base_requests": 22528,
     "base_beats_per_request": 16.0, "fixed_cycles_candidate": 5761.3,
     "fixed_cycles_baseline": 2.0},
    {"requests": 4095, "beats_per_request": 16384 / 4095, "base_requests": 1024,
     "base_beats_per_request": 16.0},
    {"requests": 20768, "beats_per_request": 2.76, "fixed_cycles": 300},
])
def test_reference_spot_reproduces_request_pricing_exactly(v):
    fn = project.get("request_pricing").fn
    v = {"profile": "axi3_hbm_pc_256", "fixed_cycles": 0, **v}
    plain, spot = fn(v), fn({**v, "spot": "u280_hbm_port"})
    for side in ("candidate", "baseline"):
        if plain[side] is None:
            assert spot[side] is None
            continue
        for k, x in plain[side].items():
            assert spot[side][k] == x, (side, k)  # bit-exact, not approx
        for k in ("time_us_low", "time_us_high"):
            assert spot[side][k] == plain[side]["time_us"]  # no ranges: a point
    if plain["baseline"] is not None:
        assert spot["candidate"]["inconclusive"] is False


def test_reference_spot_reproduces_recorded_projections(study):
    """The records `--spot u280_hbm_port` writes carry the same numbers as the existing
    request_pricing projection at every point, and a different projection label."""
    _traffic(study)
    rows = results.load(study)
    plain, _ = project.run("request_pricing", rows, dest=study, record=False,
                           settings={"fixed_from": "preamble_cycles"})
    spot, _ = project.run("request_pricing", rows, dest=study, record=False,
                          settings={"fixed_from": "preamble_cycles", "spot": "u280_hbm_port"})
    assert len(plain) == len(spot) == 3
    for p, s in zip(plain, spot, strict=True):
        for rp, rs in zip(p.records, s.records, strict=True):
            for k, m in rp["metrics"].items():
                assert rs["metrics"][k] == m, k
            assert rs["tools"]["spot_status"] == "reference"
            assert rs["tools"]["projection_label"] != rp["tools"]["projection_label"]
    # the K=1056 point of a top-k study's recorded projection (20261120T054801-63d683)
    k = next(p for p in spot if p.values["requests"] == 4224).records[0]["metrics"]
    assert k["cycles"]["value"] == pytest.approx(74696.98000000001, rel=1e-15)
    assert k["speedup"]["value"] == pytest.approx(4.922005682157, rel=1e-12)


# --- range propagation --------------------------------------------------------------------


def _side(requests, beats, fixed=0.0, op_bytes=None):
    return landing.Side(((requests, beats),), 32, fixed, op_bytes)


def test_band_is_the_grid_extreme_and_contributors_are_ranked():
    spot = landing.get("hbm3_controller")
    cand, base = _side(4000, 4, fixed=500), _side(10000, 16)
    r = landing.project_pair(spot, cand, base)
    units = {k: c.unit for k, c in spot.coefficients.items()}
    ranged = spot.ranged()
    speeds = []
    for combo in itertools.product(*(c.points for c in ranged)):
        c = {**spot.nominal(), **{x.name: v for x, v in zip(ranged, combo, strict=True)}}
        speeds.append(landing.price_job(base, c, units)["cycles"]
                      / landing.price_job(cand, c, units)["cycles"])
    lo, hi = r["bands"]["speedup"]
    assert (lo, hi) == (min(speeds), max(speeds))
    assert lo <= r["nominal"]["speedup"] <= hi
    tlo, thi = r["bands"]["time_us"]
    assert tlo < r["nominal"]["time_us"] < thi
    swings = r["swings"]["speedup"]
    widths = [s[2] - s[1] for s in swings]
    assert widths == sorted(widths, reverse=True)
    # pinning the leading coefficient to a value narrows the band
    lead = swings[0][0]
    pinned = landing.project_pair(spot.with_overrides({lead: spot.coefficients[lead].value}),
                                  cand, base)
    plo, phi = pinned["bands"]["speedup"]
    assert lo <= plo and phi <= hi and (phi - plo) < (hi - lo)


def test_shared_coefficients_do_not_move_a_ratio():
    """Both sides see the same hardware at each grid point: a refresh residual scales both
    and is never a contributor to the speedup band."""
    spot = landing.get("hbm2_controller_u280[latency=122,in_flight=64]")
    r = landing.project_pair(spot, _side(1000, 16), _side(5000, 16))
    lo, hi = r["bands"]["speedup"]
    assert hi - lo < 1e-12
    assert landing.contributors(r["swings"]["speedup"]) == []
    assert [s[0] for s in landing.contributors(r["swings"]["time_us"])] == ["residual"]


# --- inconclusive -------------------------------------------------------------------------


def test_verdict():
    assert landing.verdict(1.2, 3) == "faster"
    assert landing.verdict(0.2, 0.9) == "slower"
    assert landing.verdict(0.9, 1.5) == "inconclusive"
    assert landing.verdict(1.0, 1.5) == "inconclusive"  # touching 1 does not exclude it


def test_a_band_that_contains_one_reads_inconclusive(study):
    """Fewer bytes in many 64 B copies against a bulk baseline: whether that wins at the
    TMA depends on per-copy issue cost and copies in flight, which nobody has measured.
    The nominal (about 0.13) must not be what the record says."""
    _traffic(study, cand=(3000, 2.0, 0.0), base=(1000, 16.0, 0.0))
    projs, skipped = project.run("request_pricing", results.load(study), dest=study,
                                 tier="model", where={"BLOCK": 8},
                                 settings={"spot": "nvidia_tma_h100", "op_bytes": 64,
                                           "base_op_bytes": 16384})
    assert not skipped and len(projs) == 1
    cand = projs[0].records[0]
    m = cand["metrics"]
    assert m["speedup_low"]["value"] < 1 < m["speedup_high"]["value"]
    assert m["inconclusive"] == {"value": True, "unit": "bool"}
    assert "INCONCLUSIVE" in cand["note"] and "do not quote the nominal" in cand["note"]
    b = landing.band(cand, "speedup")
    assert b.verdict == "inconclusive" and b.text().startswith("INCONCLUSIVE")
    assert "band width led by" in cand["note"]
    lead = json.loads(cand["tools"]["spot_band"])["speedup"]
    assert len(lead) == 3 and lead[0]["coefficient"] in cand["note"]


# --- records and the stated-inputs rule ------------------------------------------------------


@pytest.mark.parametrize("name", PROVISIONAL)
def test_every_record_of_a_provisional_spot_says_so(study, name):
    _traffic(study)
    projs, skipped = project.run("request_pricing", results.load(study), dest=study,
                                 tier="model", where={"BLOCK": 8},
                                 settings={"spot": name, "fixed_from": "preamble_cycles"})
    assert not skipped
    written = results.load(study)[-2:]
    spot = landing.get(name)
    for rec in written:
        assert rec["link"] == rec["tier"] == "projection" and rec["estimated"] is True
        assert rec["tools"]["spot"] == name and rec["tools"]["spot_status"] == "provisional"
        assert rec["tools"]["projection_fidelity"] == "low"
        assert rec["tools"]["projection_label"].endswith(f"spot={name}")
        assert f"PROVISIONAL landing spot {name}" in rec["note"]
        for c in spot.coefficients.values():  # every coefficient is stated in the record
            assert rec["metrics"][f"assumed_spot_{c.name}"]["value"] == c.value
            if c.ranged:
                assert rec["metrics"][f"assumed_spot_{c.name}_low"]["value"] == c.low
        assert rec["metrics"]["time_us_low"]["value"] <= rec["metrics"]["time_us"]["value"]
        assert landing.for_record(rec).name == name
    cand = written[0]
    assert cand["role"] == "candidate" and "in_requests" in cand["metrics"]
    assert set(project.cited_ids(cand)) == {r["id"] for r in results.load(study)
                                           if r["link"] == "behaviour" and
                                           r["params"].get("BLOCK") == 8}


def test_spot_coefficients_are_not_settings(study):
    _traffic(study)
    _, skipped = project.run("request_pricing", results.load(study), dest=study, record=False,
                             tier="model", where={"BLOCK": 8},
                             settings={"spot": "ddr5_controller", "in_flight": 8})
    assert skipped and "--spot NAME[in_flight=VALUE]" in skipped[0]


# --- the band carried through end_to_end_share ------------------------------------------------


def test_end_to_end_share_carries_the_band(study):
    _traffic(study, cand=(3000, 2.0, 0.0), base=(1000, 16.0, 0.0))
    project.run("request_pricing", results.load(study), dest=study, tier="model",
                where={"BLOCK": 8}, settings={"spot": "nvidia_tma_h100", "op_bytes": 64,
                                              "base_op_bytes": 16384})
    projs, skipped = project.run("end_to_end_share", results.load(study), dest=study,
                                 tier="projection", where={"BLOCK": 8},
                                 settings={"share": 0.3})
    assert not skipped and len(projs) == 1
    rec = projs[0].records[0]
    m = rec["metrics"]
    assert m["in_unit_speedup_low"]["value"] < 1 < m["in_unit_speedup_high"]["value"]
    assert m["end_to_end_speedup_low"]["value"] < 1 < m["end_to_end_speedup_high"]["value"]
    assert m["inconclusive"]["value"] is True and "INCONCLUSIVE" in rec["note"]
    assert rec["tools"]["spot"] == "nvidia_tma_h100"
    assert rec["tools"]["spot_status"] == "provisional"
    assert landing.band(rec, "end_to_end_speedup").verdict == "inconclusive"
    assert "spot=nvidia_tma_h100" in rec["tools"]["projection_label"]


def test_end_to_end_share_band_arithmetic():
    fn = project.get("end_to_end_share").fn
    r = fn({"unit_speedup": 2.0, "unit_speedup_low": 1.5, "unit_speedup_high": 3.0,
            "share": 0.5, "share_low": 0.4, "share_high": 0.6})["candidate"]
    assert r["end_to_end_speedup_low"] == pytest.approx(1 / (0.6 + 0.4 / 1.5))
    assert r["end_to_end_speedup_high"] == pytest.approx(1 / (0.4 + 0.6 / 3.0))
    assert r["inconclusive"] is False
    plain = fn({"unit_speedup": 2.0, "share": 0.5})["candidate"]
    assert "end_to_end_speedup_low" not in plain and "inconclusive" not in plain
    with pytest.raises(ValueError, match="low <= nominal"):
        fn({"unit_speedup": 2.0, "unit_speedup_low": 2.5, "share": 0.5})


# --- readers -------------------------------------------------------------------------------


def test_compare_tiers_skips_provisional_spots(study):
    project.run("request_pricing", results.load(study), dest=study,
                settings={"spot": "hbm2_controller_u280"})
    rows = results.load(study)
    assert project.compare_tiers(rows, "cycles", "sim_rtl", model="request_pricing") == []
    project.run("request_pricing", rows, dest=study, settings={"spot": "u280_hbm_port"})
    assert project.compare_tiers(results.load(study), "cycles", "sim_rtl",
                                 model="request_pricing")


def test_checklist_hook():
    text = landing.checklist_markdown("nvidia_tma_h100")
    assert "PROVISIONAL" in text and "| Ordering |" in text
    assert text.count("\n| ") == len(landing.get("nvidia_tma_h100").differences) + 1
    assert landing.for_record({"tools": {}}) is None
    said = landing.assumptions("intel_dsa_v1")
    assert said[0].startswith("PROVISIONAL landing spot `intel_dsa_v1`")
    assert "per-operation issue cost" in said[1] and "per-job overheads" in said[1]
    assert sum(s.startswith("Not modelled:") for s in said) == len(
        landing.get("intel_dsa_v1").not_modelled)
    assert landing.assumptions("u280_hbm_port")[0].startswith("Reference")


def test_docs_pages_are_generated_from_the_spot_files():
    for name in landing.available():
        page = DOCS / f"{name}.md"
        assert page.is_file(), f"run: asp project spots --spot {name} --markdown > {page}"
        assert page.read_text() == landing.page_markdown(name) + "\n", (
            f"{page} is stale: regenerate with asp project spots --spot {name} --markdown")


# --- CLI -----------------------------------------------------------------------------------


def test_cli(study, capsys):
    _traffic(study)
    assert cli.main(["-C", str(study), "project", "spots"]) == 0
    out = capsys.readouterr().out
    assert "u280_hbm_port [reference]" in out and "nvidia_tma_h100 [provisional]" in out
    assert cli.main(["-C", str(study), "project", "spots", "--spot", "intel_dsa_v1"]) == 0
    assert "job_round_trip" in capsys.readouterr().out
    assert cli.main(["-C", str(study), "project", "request_pricing", "--tier", "model",
                     "--where", "BLOCK=8", "--set", "fixed_from=preamble_cycles",
                     "--spot", "intel_dsa_v1", "--no-record"]) == 0
    out = capsys.readouterr().out
    assert "speedup:" in out and "PROVISIONAL" in out and "asp project spots" in out
    assert cli.main(["-C", str(study), "project", "request_pricing", "--spot", "nope"]) == 2
    assert cli.main(["-C", str(study), "project", "memory_bound_stream", "--spot",
                     "intel_dsa_v1"]) == 2
