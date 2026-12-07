"""Projection models (``asp project``): the arithmetic, the binding to records, the records
written, the CLI and the predicted-against-measured comparison."""

import json
import shutil
from pathlib import Path

import pytest

from agentsparse import cli, project, results
from agentsparse.estimators.hbm_pricing import hbm_pricing
from agentsparse.project import ProjectionError
from agentsparse.project.models import _mix

FIXTURE = Path(__file__).parent / "fixtures" / "dossier" / "study"


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # `asp -C` chdirs the process; monkeypatch restores it


@pytest.fixture
def study(tmp_path):
    """A copy of the fixture study without its projection records."""
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst)
    path = dst / "results" / "records.jsonl"
    keep = [line for line in path.read_text().splitlines()
            if json.loads(line)["link"] != "projection"]
    path.write_text("\n".join(keep) + "\n")
    return dst


def measured(study):
    return results.load(study)


# --- registry and arithmetic ------------------------------------------------------------


def test_registry_and_describe():
    assert project.available() == ["area_overhead", "end_to_end_share", "memory_bound_stream",
                                   "request_pricing"]
    for name in project.available():
        m = project.get(name)
        assert m.assumptions and m.outputs and m.inputs
        text = m.describe()
        assert "Assumptions:" in text and m.inputs[0].name in text
    with pytest.raises(KeyError, match="registered"):
        project.get("roofline")


def test_memory_bound_stream_arithmetic():
    fn = project.get("memory_bound_stream").fn
    r = fn({"bytes": 1e6, "port_efficiency": 0.5, "base_bytes": 1e6,
            "base_port_efficiency": 1.0, "channel_gbps": 10.0, "channels": 2, "jobs": 1})
    assert r["candidate"]["time_us"] == pytest.approx(1e6 / (0.5 * 10e9 * 2) * 1e6)
    assert r["baseline"]["time_us"] == pytest.approx(50.0)
    assert r["candidate"]["speedup"] == pytest.approx(0.5)
    assert r["candidate"]["gbps"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        fn({"bytes": 1, "port_efficiency": 1.5, "channel_gbps": 1, "channels": 1, "jobs": 1})
    no_base = fn({"bytes": 1e6, "port_efficiency": 1.0, "channel_gbps": 1, "channels": 1,
                  "jobs": 1})
    assert no_base["baseline"] is None and "speedup" not in no_base["candidate"]


def test_end_to_end_share_is_amdahl():
    fn = project.get("end_to_end_share").fn
    r = fn({"unit_speedup": 2.0, "share": 0.5})["candidate"]
    assert r["end_to_end_speedup"] == pytest.approx(1 / 0.75)
    assert r["time_saved"] == pytest.approx(0.25)
    slower = fn({"unit_speedup": 0.5, "share": 0.2})["candidate"]
    assert slower["end_to_end_speedup"] < 1 and slower["time_saved"] < 0
    with pytest.raises(ValueError, match="share"):
        fn({"unit_speedup": 2.0, "share": 1.5})


def test_request_pricing_wraps_hbm_pricing():
    assert _mix(4095, 16384 / 4095) == [(4091, 4), (4, 5)]
    assert _mix(64, 16.0) == [(64, 16)]
    fn = project.get("request_pricing").fn
    r = fn({"requests": 64, "beats_per_request": 16.0, "profile": "axi3_hbm_pc_256",
            "fixed_cycles": 0})
    direct = hbm_pricing([{"name": "s", "ports": [{"name": "p", "requests": [(64, 16)]}]}])
    assert r["candidate"]["cycles"] == pytest.approx(direct["cycles"])
    assert r["candidate"]["time_us"] == pytest.approx(direct["us"])
    with pytest.raises(ValueError, match="unknown profile"):
        fn({"requests": 1, "beats_per_request": 1, "profile": "nope", "fixed_cycles": 0})


def test_area_overhead():
    fn = project.get("area_overhead").fn
    r = fn({"metric": "area_um2", "area": 300.0, "base_area": 100.0, "ref_area": 1000.0,
            "ref_name": "x"})
    assert r["candidate"] == {"overhead": 0.3, "delta_overhead": 0.2}
    assert r["baseline"] == {"overhead": 0.1}


# --- binding records and writing projections -------------------------------------------


def test_run_binds_best_tier_and_cites(study):
    rows = measured(study)
    by_id = {r["id"]: r for r in rows}
    projs, skipped = project.run("memory_bound_stream", rows, dest=study,
                                 settings={"channel_gbps": 19.2, "channels": 8})
    assert not skipped and len(projs) == 2
    written = results.load(study)[len(rows):]
    assert len(written) == 4  # candidate and baseline per point
    for rec in written:
        assert rec["link"] == "projection" and rec["tier"] == "projection"
        assert rec["estimated"] is True
        assert rec["tools"]["projection"] == "memory_bound_stream"
        cited = project.cited_ids(rec)
        assert cited and all(i in by_id for i in cited)
        # measured beats estimated, and the card beats simulation
        assert {by_id[i]["tier"] for i in cited} == {"fpga"}
        assert rec["metrics"]["assumed_channel_gbps"] == {"value": 19.2, "unit": "GB/s"}
        src = by_id[cited[0]] if rec["role"] == "candidate" else next(
            by_id[i] for i in cited if by_id[i]["role"] == "baseline")
        assert rec["metrics"]["in_port_efficiency"]["value"] == results.value(
            src, "port_efficiency")
        assert rec["params"] == src["params"]
    pairs = results.vs_baseline(results.load(study), "time_us", tier="projection")
    assert len(pairs) == 2 and all(p["baseline_id"] for p in pairs)


def test_missing_input_skips_with_reason(study):
    projs, skipped = project.run("memory_bound_stream", measured(study), dest=study,
                                 record=False)
    assert projs == [] and len(skipped) == 2
    assert all("channel_gbps" in s for s in skipped)


def test_stated_value_wins_and_is_an_assumption(study):
    projs, _ = project.run("memory_bound_stream", measured(study), dest=study, record=False,
                           settings={"channel_gbps": 10.0, "port_efficiency": 0.5},
                           where={"BLOCK": 4})
    assert len(projs) == 1
    cand = projs[0].records[0]
    assert projs[0].origins["port_efficiency"] == "stated"
    assert "assumed_port_efficiency" in cand["metrics"]
    assert "in_port_efficiency" not in cand["metrics"]


def test_bad_settings_are_refused(study):
    with pytest.raises(ProjectionError, match="no input"):
        project.run("memory_bound_stream", measured(study), settings={"bandwidth": 1})
    with pytest.raises(ProjectionError, match="a number"):
        project.run("memory_bound_stream", measured(study), dest=study,
                    settings={"channel_gbps": "fast"})


def test_private_records_never_enter_an_open_study(study):
    rows = measured(study)
    for r in rows:
        r["visibility"] = "private"
    with pytest.raises(ProjectionError, match="private"):
        project.run("memory_bound_stream", rows, dest=study, settings={"channel_gbps": 1.0})


def test_projection_of_a_projection(study):
    rows = measured(study)
    project.run("memory_bound_stream", rows, dest=study, settings={"channel_gbps": 19.2})
    project.run("request_pricing", results.load(study), dest=study)
    projs, skipped = project.run("end_to_end_share", results.load(study), dest=study,
                                 settings={"share": 0.2})
    assert not skipped and len(projs) == 4  # two points x two source models
    sources = {p.records[0]["tools"]["projection_of"] for p in projs}
    assert sources == {"memory_bound_stream", "request_pricing"}


def test_area_overhead_uses_the_chosen_metric(study):
    projs, _ = project.run("area_overhead", measured(study), dest=study, record=False,
                           settings={"metric": "lut", "ref_area": 10000})
    assert len(projs) == 2
    cand = projs[0].records[0]
    assert cand["metrics"]["in_area"]["unit"] == "count"
    assert cand["metrics"]["assumed_ref_area"]["unit"] == "count"
    assert "delta_overhead" not in cand["metrics"]  # no LUT baseline in the fixture


# --- compare ---------------------------------------------------------------------------


def test_compare_and_compare_tiers(study):
    project.run("request_pricing", measured(study), dest=study)
    rows = results.load(study)
    gaps = project.compare_tiers(rows, "cycles", "sim_rtl", model="request_pricing")
    assert len(gaps) == 4  # two points, candidate and baseline
    for g in gaps:
        assert g["gap"] == pytest.approx(g["predicted"] / g["measured"] - 1)
    one = project.compare({"id": "a", "tier": "projection", "metrics": {
        "cycles": {"value": 90, "unit": "count"}}},
        {"id": "b", "tier": "sim_rtl", "metrics": {"cycles": {"value": 100, "unit": "count"}}})
    assert one[0]["gap"] == pytest.approx(-0.1) and one[0]["measured_id"] == "b"


# --- CLI -------------------------------------------------------------------------------


def test_cli_end_to_end(study, capsys):
    n0 = len(results.load(study))
    assert cli.main(["-C", str(study), "project", "list"]) == 0
    assert cli.main(["-C", str(study), "project", "memory_bound_stream", "--describe"]) == 0
    assert cli.main(["-C", str(study), "project", "memory_bound_stream", "--set",
                     "channel_gbps=19.2", "--set", "channels=8"]) == 0
    out = capsys.readouterr().out
    assert "2 point(s), 4 record(s) recorded" in out and "estimate" in out
    assert len(results.load(study)) == n0 + 4
    assert cli.main(["-C", str(study), "project", "request_pricing", "--no-record"]) == 0
    assert len(results.load(study)) == n0 + 4
    assert cli.main(["-C", str(study), "project", "request_pricing"]) == 0
    capsys.readouterr()
    assert cli.main(["-C", str(study), "project", "compare", "--metric", "cycles",
                     "--measured", "fpga", "--model", "request_pricing"]) == 0
    assert "predicted_id" in capsys.readouterr().out
    assert cli.main(["-C", str(study), "project", "nope"]) == 2
    assert cli.main(["-C", str(study), "project", "memory_bound_stream"]) == 1  # no bandwidth


# --- per-side fixed cycles and the identity of a projection (results.md) ----------------


def _traffic(study, preamble: tuple[int, int]) -> None:
    """A candidate/baseline pair of model-tier traffic records at BLOCK=8, each with the
    cycles it spends before its first request."""
    for role, requests, pre in (("candidate", 512, preamble[0]), ("baseline", 2048, preamble[1])):
        results.append(study, results.record(
            study, link="behaviour", tier="model", role=role, params={"BLOCK": 8, "N": 4096},
            metrics={"requests": requests, "beats_per_request": 16.0,
                     "preamble_cycles": (pre, "cycles")}))


def test_request_pricing_per_side_fixed_cycles():
    fn = project.get("request_pricing").fn
    v = {"requests": 512, "beats_per_request": 16.0, "base_requests": 2048,
         "base_beats_per_request": 16.0, "profile": "axi3_hbm_pc_256", "fixed_cycles": 0}
    free = fn(v)["candidate"]
    r = fn({**v, "fixed_cycles_candidate": 1000, "fixed_cycles_baseline": 2})
    cand = r["candidate"]
    assert cand["cycles"] == pytest.approx(free["cycles"] + 1000)
    assert cand["speedup_no_fixed"] == pytest.approx(free["speedup"])
    assert cand["speedup"] < free["speedup"]
    assert cand["fixed_share"] == pytest.approx(1000 / cand["cycles"])
    assert "fixed cycles candidate 1000, baseline 2" in r["note"]
    # the single input is a shorthand for both sides
    both = fn({**v, "fixed_cycles": 50})
    assert both["baseline"]["cycles"] == pytest.approx(fn(v)["baseline"]["cycles"] + 50)
    with pytest.raises(ValueError, match="negative"):
        fn({**v, "fixed_cycles_candidate": -1})


def test_request_pricing_binds_fixed_cycles_from_records(study):
    _traffic(study, (5000, 2))
    projs, skipped = project.run("request_pricing", results.load(study), dest=study,
                                 tier="model", where={"BLOCK": 8},
                                 settings={"fixed_from": "preamble_cycles"})
    assert not skipped and len(projs) == 1
    p = projs[0]
    assert p.values["fixed_cycles_candidate"] == 5000 and p.values["fixed_cycles_baseline"] == 2
    cand, base = p.records
    assert cand["metrics"]["in_fixed_cycles_candidate"]["value"] == 5000
    assert base["metrics"]["in_fixed_cycles_baseline"]["value"] == 2
    assert cand["tools"]["projection_label"] == "fixed_from=preamble_cycles"
    assert cand["metrics"]["speedup"]["value"] < cand["metrics"]["speedup_no_fixed"]["value"]
    # a stated per-side value wins over the record
    projs, _ = project.run("request_pricing", results.load(study), dest=study, record=False,
                           tier="model", where={"BLOCK": 8},
                           settings={"fixed_from": "preamble_cycles",
                                     "fixed_cycles_baseline": 0})
    assert projs[0].origins["fixed_cycles_baseline"] == "stated"


def test_stated_inputs_are_part_of_a_projections_identity(study):
    from agentsparse.dossier.evidence import groups

    project.run("request_pricing", measured(study), dest=study, where={"BLOCK": 4},
                tier="model")
    for share in (0.2, 0.3, 0.3):
        project.run("end_to_end_share", results.load(study), dest=study,
                    settings={"share": share})
    rows = [r for r in results.load(study) if r["tools"].get("projection") == "end_to_end_share"]
    assert len(rows) == 3
    labels = [r["tools"]["projection_label"] for r in rows]
    assert labels == ["share=0.2", "share=0.3", "share=0.3"]
    keys = {results.projection_key(r) for r in rows}
    assert len(keys) == 2  # two shares; the third run is a re-run of the second
    g = [g for g in groups(rows, "projection")][0]
    assert len(g.latest) == 2 and max(len(v) for v in g.runs.values()) == 2
    # an explicit label names a run
    projs, _ = project.run("end_to_end_share", results.load(study), dest=study, record=False,
                           settings={"share": 0.3}, label="mlp only")
    assert projs[0].records[0]["tools"]["projection_label"] == "mlp only"


def test_projection_pairs_only_within_one_projection(study):
    _traffic(study, (5000, 2))
    rows = results.load(study)
    project.run("request_pricing", rows, dest=study, tier="model", where={"BLOCK": 8})
    project.run("request_pricing", results.load(study), dest=study, tier="model",
                where={"BLOCK": 8}, settings={"fixed_from": "preamble_cycles"})
    pairs = results.vs_baseline(results.load(study), "cycles", tier="projection")
    assert len(pairs) == 2
    by_id = {r["id"]: r for r in results.load(study)}
    for p in pairs:
        cand, base = by_id[p["candidate_id"]], by_id[p["baseline_id"]]
        assert results.projection_key(cand) == results.projection_key(base)


def test_projection_baseline_carries_the_baselines_variant(study):
    """The baseline side of a projection takes [baseline] variant (else the consumed
    baseline record's), never the candidate's; params stay the candidate's (results.md)."""
    for role, variant, requests in (("candidate", "fast", 512), ("baseline", "plain", 2048)):
        results.append(study, results.record(
            study, link="behaviour", tier="model", role=role, variant=variant,
            params={"BLOCK": 8, "N": 4096},
            metrics={"requests": requests, "beats_per_request": 16.0}))
    before = len(results.load(study))
    project.run("request_pricing", results.load(study), dest=study, where={"BLOCK": 8},
                tier="model")
    new = results.load(study)[before:]
    cand = next(r for r in new if r["role"] == "candidate")
    base = next(r for r in new if r["role"] == "baseline")
    assert cand["variant"] == "fast" and base["variant"] == "plain"
    assert base["params"] == cand["params"]
    # a declared [baseline] variant wins
    with (study / "study.toml").open("a") as fh:
        fh.write('\n[baseline]\nparams = {BLOCK = 1}\nvariant = "dense"\n')
    before = len(results.load(study))
    project.run("request_pricing", results.load(study), dest=study, where={"BLOCK": 8},
                tier="model", label="again")
    new = results.load(study)[before:]
    assert {r["role"]: r.get("variant") for r in new} == {"candidate": "fast",
                                                         "baseline": "dense"}
    pairs = [p for p in results.vs_baseline(results.load(study), "time_us", tier="projection")
             if p["candidate_id"] in {r["id"] for r in new}]
    assert pairs and all(p["baseline_id"] in {r["id"] for r in new} for p in pairs)
