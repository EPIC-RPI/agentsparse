import copy
import json
import multiprocessing as mp
import subprocess

import pytest

from agentsparse import results
from agentsparse.results import RecordError


def make_study(root, name="demo", visibility="open", harness="memory-path"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "study.toml").write_text(
        f'[study]\nname = "{name}"\ntop = "demo_top"\nvisibility = "{visibility}"\n'
        f'[harness]\nname = "{harness}"\nbaseline = "pass_through"\n'
    )
    return root


GOOD = {
    "schema": 1,
    "id": "20261120T031502-7f3a",
    "ts": "2026-11-20T03:15:02-0500",
    "study": "topk-matvec",
    "visibility": "open",
    "unit": "topk_matvec",
    "variant": "threshold-select",
    "role": "candidate",
    "params": {"N_IN": 1024, "K": 32},
    "harness": "none",
    "workload": "w",
    "link": "cost",
    "tier": "route_fpga",
    "estimated": False,
    "ok": True,
    "metrics": {"lut": {"value": 7409, "unit": "count"}, "wns_ns": {"value": 0.925, "unit": "ns"}},
    "tools": {"vivado": "2023.2.2"},
    "source": {"commit": "abc1234", "dirty": False, "package": "0.2.0"},
    "artifacts": ["build/synth/topk_matvec.json"],
    "note": "",
}


def test_contract_example_is_valid():
    assert results.problems(GOOD) == []
    assert set(results.REQUIRED) == {
        "schema",
        "id",
        "ts",
        "study",
        "visibility",
        "unit",
        "role",
        "params",
        "harness",
        "link",
        "tier",
        "estimated",
        "ok",
        "metrics",
        "tools",
        "source",
    }


@pytest.mark.parametrize("field", results.REQUIRED)
def test_each_required_field_missing(field):
    rec = copy.deepcopy(GOOD)
    del rec[field]
    with pytest.raises(RecordError, match=f"{field} is required"):
        results.validate(rec)


@pytest.mark.parametrize("field", ["visibility", "role", "link", "tier"])
def test_each_enum_rejects_unknown_value(field):
    rec = copy.deepcopy(GOOD)
    rec[field] = "bogus"
    with pytest.raises(RecordError, match=f"{field} must be one of"):
        results.validate(rec)


def test_enums_follow_contract():
    assert results.enum("visibility") == ("open", "private")
    assert results.enum("role") == ("candidate", "baseline")
    assert results.enum("link") == ("function", "accuracy", "cost", "behaviour", "projection")
    assert len(results.enum("tier")) == 15 and "formal" in results.enum("tier")
    assert "est_hls" in results.enum("tier")


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda r: r.update(schema=2), "schema must be 1"),
        (lambda r: r.update(id="abc"), "id"),
        (lambda r: r.update(ts="yesterday"), "ts"),
        (lambda r: r.update(estimated="no"), "estimated must be boolean"),
        (lambda r: r.update(ok=1), "ok must be boolean"),
        (lambda r: r.update(params=[1]), "params must be object"),
        (lambda r: r.update(varient="x"), "varient is not a known field"),
        (lambda r: r["metrics"].update(lut=7409), "metrics.lut must be object"),
        (lambda r: r["metrics"].update(lut={"value": 1}), "metrics.lut.unit is required"),
        (lambda r: r["metrics"].update(lut={"value": "7k", "unit": "count"}), "value"),
        (lambda r: r["metrics"].update(LUTs={"value": 1, "unit": "count"}), "LUTs"),
        (lambda r: r["tools"].update(vivado=2023), "tools.vivado must be string"),
        (lambda r: r["source"].pop("dirty"), "source.dirty is required"),
        (lambda r: r.update(study=""), "study must not be empty"),
        (lambda r: r.update(tier="model"), "estimated must be true"),
        (lambda r: r.update(link="projection", tier="projection"), "estimated must be true"),
    ],
)
def test_type_and_rule_failures(mutate, needle):
    rec = copy.deepcopy(GOOD)
    mutate(rec)
    with pytest.raises(RecordError, match=needle):
        results.validate(rec)


def test_record_fills_study_fields_and_source(tmp_path):
    root = make_study(tmp_path / "s")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "study.toml"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qm",
            "init",
        ],
        check=True,
    )
    rec = results.record(
        root,
        link="cost",
        tier="synth_fpga",
        metrics={"lut": 10, "gbps": (3.5, "GB/s"), "bit_exact": True},
        tools={"vivado": "2023.2"},
        params={"K": 8},
        variant="v1",
    )
    assert (rec["study"], rec["visibility"], rec["unit"], rec["harness"]) == (
        "demo",
        "open",
        "demo_top",
        "memory-path",
    )
    assert rec["metrics"]["lut"] == {"value": 10, "unit": "count"}
    assert rec["metrics"]["gbps"] == {"value": 3.5, "unit": "GB/s"}
    assert rec["metrics"]["bit_exact"]["unit"] == "bool"
    assert rec["estimated"] is False
    assert len(rec["source"]["commit"]) >= 4 and rec["source"]["dirty"] is False
    # appending records does not make the study dirty
    results.append(root, rec)
    assert (
        results.record(root, link="cost", tier="synth_fpga", metrics={})["source"]["dirty"] is False
    )
    (root / "study.toml").write_text((root / "study.toml").read_text() + "\n")
    assert (
        results.record(root, link="cost", tier="synth_fpga", metrics={})["source"]["dirty"] is True
    )


def test_record_without_study(tmp_path):
    rec = results.record(
        None,
        link="cost",
        tier="model",
        metrics={"cycles": 100},
        study="adhoc",
        visibility="open",
        unit="u",
    )
    assert rec["harness"] == "none" and rec["estimated"] is True
    assert rec["source"]["package"]
    results.append(tmp_path / "out.jsonl", rec)
    assert results.load(tmp_path / "out.jsonl") == [rec]
    with pytest.raises(RecordError, match="study is required"):
        results.record(tmp_path, link="cost", tier="model", metrics={}, visibility="open", unit="u")


def test_record_rejects_unitless_unknown_metric_and_visibility_clash(tmp_path):
    root = make_study(tmp_path / "s")
    with pytest.raises(RecordError, match="give a unit"):
        results.record(root, link="cost", tier="fpga", metrics={"gbps": 3.5})
    with pytest.raises(RecordError, match="contradicts"):
        results.record(root, link="cost", tier="fpga", metrics={}, visibility="private")


def test_append_refuses_private_record_in_open_study(tmp_path):
    root = make_study(tmp_path / "s")
    rec = dict(GOOD, visibility="private")
    with pytest.raises(RecordError, match="private record cannot go into open study"):
        results.append(root, rec)
    assert not results.records_path(root).exists()


def test_load_reports_bad_line(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(GOOD) + "\n\n" + '{"schema": 1, "id"\n')
    with pytest.raises(RecordError, match=r"r.jsonl:3: not JSON"):
        results.load(path)
    assert results.load(tmp_path / "missing.jsonl") == []


def rec_at(
    role,
    tier,
    params,
    value,
    unit="u",
    variant="v",
    ts="2026-11-20T03:15:02-0500",
    metric="time_us",
    workload="w",
    rid="20261120T031502-0000",
    study="topk-matvec",
):
    r = copy.deepcopy(GOOD)
    r.update(
        role=role,
        tier=tier,
        params=params,
        unit=unit,
        variant=variant,
        ts=ts,
        workload=workload,
        id=rid,
        study=study,
        estimated=tier in ("model", "projection"),
        metrics={metric: {"value": value, "unit": "us"}},
    )
    return r


def test_select_filters_fields_and_params():
    rows = [rec_at("candidate", "fpga", {"K": 8}, 1.0), rec_at("baseline", "fpga", {"K": 32}, 2)]
    assert len(results.select(rows, role="candidate")) == 1
    assert len(results.select(rows, K="32")) == 1  # CLI strings match ints
    assert len(results.select(rows, tier=["fpga", "cosim"])) == 2
    assert results.select(rows, N=1) == []


def test_vs_baseline_pairs_by_params_and_tier_and_reports_missing():
    rows = [
        rec_at("candidate", "fpga", {"K": 8}, 30.0, rid="20261120T000000-0001"),
        rec_at("candidate", "fpga", {"K": 32}, 50.0, rid="20261120T000000-0002"),
        rec_at("candidate", "cosim", {"K": 8}, 25.0, rid="20261120T000000-0003"),
        # two baselines at K=8 fpga: the later one wins
        rec_at(
            "baseline",
            "fpga",
            {"K": 8},
            100.0,
            unit="pass",
            ts="2026-11-20T01:00:00-0500",
            rid="20261120T000000-0004",
        ),
        rec_at(
            "baseline",
            "fpga",
            {"K": 8},
            60.0,
            unit="pass",
            ts="2026-11-20T02:00:00-0500",
            rid="20261120T000000-0005",
        ),
        # baseline at a different tier must not pair with the fpga candidate at K=32
        rec_at("baseline", "cosim", {"K": 32}, 10.0, unit="pass", rid="20261120T000000-0006"),
    ]
    out = {(r["tier"], r["params"]["K"]): r for r in results.vs_baseline(rows, "time_us")}
    assert out[("fpga", 8)]["baseline"] == 60.0 and out[("fpga", 8)]["ratio"] == 0.5
    assert out[("fpga", 8)]["baseline_n"] == 2
    assert out[("fpga", 8)]["baseline_id"] == "20261120T000000-0005"
    assert out[("fpga", 32)]["baseline"] is None and out[("fpga", 32)]["ratio"] is None
    assert out[("cosim", 8)]["baseline"] is None
    only = results.vs_baseline(rows, "time_us", tier="fpga")
    assert {r["tier"] for r in only} == {"fpga"} and len(only) == 2
    assert results.vs_baseline(rows, "lut") == []


def test_vs_baseline_ignores_failed_records_and_other_workloads():
    rows = [
        rec_at("candidate", "fpga", {"K": 8}, 30.0),
        rec_at("baseline", "fpga", {"K": 8}, 60.0, workload="other"),
    ]
    bad = rec_at("baseline", "fpga", {"K": 8}, 60.0)
    bad["ok"] = False
    (row,) = results.vs_baseline([*rows, bad], "time_us")
    assert row["baseline"] is None


def test_fidelity_pairs_same_point_across_tiers():
    rows = [
        rec_at("candidate", "synth_fpga", {"K": 8}, 120, metric="lut"),
        rec_at("candidate", "route_fpga", {"K": 8}, 100, metric="lut"),
        rec_at("candidate", "synth_fpga", {"K": 32}, 300, metric="lut"),  # no route: unpaired
        rec_at("candidate", "route_fpga", {"K": 8}, 100, metric="lut", variant="other"),
        rec_at("candidate", "synth_fpga", {"K": 8}, 90, metric="lut", variant="other"),
    ]
    pairs = results.fidelity(rows, "lut", "synth_fpga", "route_fpga")
    got = {(p["variant"], p["params"]["K"]): p["ratio"] for p in pairs}
    assert got == {("v", 8): 1.2, ("other", 8): 0.9}
    summary = results.fidelity_summary(pairs)
    assert summary["n"] == 2 and summary["min"] == 0.9 and summary["max"] == 1.2
    assert abs(summary["geomean"] - (1.2 * 0.9) ** 0.5) < 1e-12
    with pytest.raises(ValueError):
        results.fidelity(rows, "lut", "fpga", "fpga")


def test_fidelity_pairs_a_record_with_the_legacy_clock_key_beside_clk_mhz():
    rows = [
        rec_at("candidate", "synth_asic", {"K": 8, "clk_mhz": 300}, 50.0, metric="area_um2"),
        rec_at("candidate", "route_asic", {"K": 8, "clk_mhz": 300.0, "CLK_MHZ": 300.0}, 40.0,
               metric="area_um2"),
        rec_at("candidate", "route_asic", {"K": 8, "clk_mhz": 250.0}, 30.0,
               metric="area_um2", variant="other"),
        rec_at("candidate", "synth_asic", {"K": 8, "CLK_MHZ": 300}, 33.0, metric="area_um2",
               variant="other"),  # another clock: no pair
    ]
    (pair,) = results.fidelity(rows, "area_um2", "synth_asic", "route_asic")
    assert pair["variant"] == "v" and pair["ratio"] == 1.25


def test_table_markdown():
    rows = [rec_at("candidate", "fpga", {"K": 8}, 1.5)]
    md = results.table(rows)
    assert md.splitlines()[0] == "| unit | variant | role | tier | params | time_us |"
    assert "| u | v | candidate | fpga | K=8 | 1.5 |" in md
    md = results.table(rows, ["K", "time_us", "metrics.time_us.unit", "id"])
    assert md.splitlines()[2] == "| 8 | 1.5 | us | 20261120T031502-0000 |"


def _worker(args):
    path, worker, count = args
    for i in range(count):
        rec = results.record(
            None,
            link="cost",
            tier="sim_rtl",
            metrics={"cycles": i},
            params={"worker": worker, "i": i, "pad": "x" * 9000},
            study="adhoc",
            visibility="open",
            unit="u",
        )
        results.append(path, rec)


def test_concurrent_appends_write_whole_lines(tmp_path):
    path = tmp_path / "results" / "records.jsonl"
    workers, count = 8, 40
    with mp.get_context("fork").Pool(workers) as pool:
        pool.map(_worker, [(str(path), w, count) for w in range(workers)])
    lines = path.read_text().splitlines()
    assert len(lines) == workers * count
    rows = results.load(path)  # every line parses and validates
    assert {(r["params"]["worker"], r["params"]["i"]) for r in rows} == {
        (w, i) for w in range(workers) for i in range(count)
    }
    assert len({r["id"] for r in rows}) == len(rows)


def _draws(monkeypatch, *hexes):
    """secrets.token_hex returning ``hexes`` in turn: a forced collision of the draws."""
    from agentsparse.results import records as rec_mod

    seq = iter(hexes)
    monkeypatch.setattr(rec_mod.secrets, "token_hex", lambda n: next(seq))


def _adhoc(i: int) -> dict:
    return results.record(None, link="cost", tier="sim_rtl", metrics={"cycles": i},
                          params={"i": i}, study="adhoc", visibility="open", unit="u")


def test_an_id_drawn_twice_in_one_process_is_drawn_again(monkeypatch):
    """Review of 2026-11-27: ids are this second and 24 random bits, and a draw was never
    checked, so the concurrent-append test above failed about once in 300 runs (two of
    320 records shared an id). A draw this process minted already is drawn again."""
    from datetime import datetime

    from agentsparse.results import records as rec_mod

    _draws(monkeypatch, "aaaaaa", "aaaaaa", "bbbbbb")
    now = datetime(2026, 11, 27, 12, 0, 0)  # one second for both: a collision, not a race
    a, b = rec_mod._new_id(now), rec_mod._new_id(now)
    assert a == "20261127T120000-aaaaaa" and b == "20261127T120000-bbbbbb"


def test_an_id_another_process_wrote_meanwhile_is_minted_again_at_append(tmp_path,
                                                                           monkeypatch):
    """Another process's record with the same id is in the file (same second, same draw):
    the append mints this record's id again instead of writing a second line with it."""
    path = tmp_path / "results" / "records.jsonl"
    _draws(monkeypatch, "cccccc", "dddddd")
    mine = _adhoc(1)
    theirs = {**copy.deepcopy(mine), "params": {"i": 99}}
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(theirs) + "\n")  # written by "the other process"
    results.append(path, mine)
    rows = results.load(path)
    assert len(rows) == 2 and len({r["id"] for r in rows}) == 2
    assert mine["id"].endswith("-dddddd") and mine["id"][:15] == theirs["id"][:15]
    # an id not minted here and already in the file is still refused
    with pytest.raises(RecordError, match="already a record"):
        results.append(path, copy.deepcopy(theirs))


def test_a_recorder_hands_back_the_id_it_wrote_after_a_re_mint(tmp_path, monkeypatch):
    """Re-review of 2026-11-27 (N2): a re-minted id must reach the caller. The flow's
    Recorder returns the record it wrote and lists it in ``written``; both carry the id on
    file, never the one drawn first (append replaces it in the caller's record)."""
    from agentsparse.flow.records import Recorder
    from agentsparse.results import records as rec_mod

    root = tmp_path / "s"
    (root / "results").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    theirs = results.record(root, link="cost", tier="sim_rtl", metrics={"cycles": 1},
                            params={"i": 0}, unit="u")  # another process's record
    (root / "results" / "records.jsonl").write_text(json.dumps(theirs) + "\n")
    real, calls = rec_mod._new_id, []

    def draw(now, taken=frozenset()):  # the first draw collides with theirs
        calls.append(now)
        return theirs["id"] if len(calls) == 1 else real(now, taken)

    monkeypatch.setattr(rec_mod, "_new_id", draw)
    recorder = Recorder(root, {"i": 1}, role="candidate")
    rec = recorder.add(link="cost", tier="sim_rtl", metrics={"cycles": (2, "count")},
                       ok=True)
    on_file = [r["id"] for r in results.load(root)]
    assert len(calls) == 2 and rec is not None and rec["id"] != theirs["id"]
    assert on_file == [theirs["id"], rec["id"]] and recorder.written[-1]["id"] == rec["id"]
