"""Memory preset as part of a record's point (results.md, harness.md): the default preset,
params.memory on every simulated record, and pairing within one preset."""

import json

from agentsparse import results
from agentsparse.harness.memory_path import records as mp_records
from agentsparse.harness.memory_path.model import config
from agentsparse.harness.memory_path.model.estimate import MEMORY_PROFILE, PROFILE
from agentsparse.hwtools.sim import AxiReadMemory
from agentsparse.results import conventions

P = config.params()
_IDS = iter(range(1, 1 << 20))


def _rec(tier, role, unit, params, variant=None, value=0.5, ts="2026-11-01T10:00:00-0500",
         harness="memory-path"):
    r = {"schema": 1, "id": f"20261101T100000-{next(_IDS):06x}",
         "ts": ts, "study": "s", "visibility": "open", "unit": unit, "role": role,
         "params": params, "harness": harness, "link": "behaviour", "tier": tier,
         "estimated": tier == "model", "ok": True,
         "metrics": {"port_efficiency": {"value": value, "unit": "fraction"}},
         "tools": {}, "source": {"commit": "x", "dirty": False, "package": "0"}}
    if variant:
        r["variant"] = variant
    return r


def test_default_preset_and_its_profile():
    assert mp_records.DEFAULT_MEMORY == "hbm_u280_banks2" in AxiReadMemory.PRESETS
    assert MEMORY_PROFILE[mp_records.DEFAULT_MEMORY] == PROFILE == "axi3_hbm_pc_256_banks2"
    for name in ("hbm_u280", "hbm_u280_banks"):  # the old presets stay available by name
        assert name in AxiReadMemory.PRESETS and name in MEMORY_PROFILE


def test_load_keeps_records_plain_and_conventions_flag_missing_preset(tmp_path):
    rows = [_rec("sim_rtl", "candidate", "u", {"n": 1}),
            _rec("sim_rtl", "candidate", "u", {"n": 1}, variant="hbm_u280_banks"),
            {**_rec("model", "candidate", "u", {"n": 1}, variant="dense+hbm_u280_banks"),
             "tools": {"estimator": "hbm_pricing:axi3_hbm_pc_256_banks"}},
            _rec("sim_rtl", "candidate", "u", {"n": 1, "memory": "hbm_u280_banks2"}),
            _rec("fpga", "candidate", "u", {"n": 1}),
            {**_rec("sim_rtl", "candidate", "u", {"n": 1}), "link": "function"},
            # a study's own model-tier record (request counts): not a memory-model result
            _rec("model", "candidate", "u", {"n": 1})]
    f = tmp_path / "records.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = results.load(f)
    assert [r["params"].get("memory") for r in got] == [
        None, None, None, "hbm_u280_banks2", None, None, None]
    assert [r.get("variant") for r in got] == [
        None, "hbm_u280_banks", "dense+hbm_u280_banks", None, None, None, None]
    assert [bool(conventions.problems(r)) for r in got] == [
        True, True, True, False, False, False, False]


def test_pairs_form_within_one_preset_and_fidelity_meets_the_card():
    a = {"n": 1, "memory": "hbm_u280"}
    b = {"n": 1, "memory": "hbm_u280_banks2"}
    rows = [_rec("sim_rtl", "candidate", "u", a, value=0.4),
            _rec("sim_rtl", "baseline", "mp_passthrough", a, value=0.8),
            _rec("sim_rtl", "candidate", "u", b, value=0.3),
            _rec("fpga", "candidate", "u", {"n": 1}, value=0.25),
            _rec("projection", "candidate", "u", {"n": 1}, value=0.35)]
    pairs = results.vs_baseline(rows, "port_efficiency", tier="sim_rtl")
    by = {p["params"]["memory"]: p for p in pairs}
    assert by["hbm_u280"]["ratio"] == 0.5 and by["hbm_u280_banks2"]["baseline"] is None
    fid = results.fidelity(rows, "port_efficiency", "sim_rtl", "fpga")
    assert sorted((p["params"]["memory"], p["ratio"]) for p in fid) == [
        ("hbm_u280", 1.6), ("hbm_u280_banks2", 1.2)]
    proj = results.fidelity(rows, "port_efficiency", "projection", "sim_rtl")
    assert sorted(p["params"]["memory"] for p in proj) == ["hbm_u280", "hbm_u280_banks2"]


def test_stream_records_state_the_preset(tmp_path):
    from agentsparse.harness.stream import records as st_records

    (tmp_path / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n')
    counters = {k: 1 for k in ("busy_cycles", "in_beats", "out_beats", "latency_cycles",
                               "in_stall_cycles", "out_stall_cycles")}
    res = {"unit": "st_passthrough", "role": "baseline", "point": {}, "bit_exact": True,
           "mismatches": [], "memory_model": {"preset": "hbm_u280_banks2"},
           "counters": counters, "in_beats_per_cycle": 1.0, "out_beats_per_cycle": 1.0,
           "time_us": 1.0}
    st_records.record_run(tmp_path, res, {"IN_W": 8}, tier="sim_rtl", tools={})
    st_records.record_run(tmp_path, res, {"IN_W": 8}, tier="fpga", tools={})
    sim, card = results.load(tmp_path)
    assert sim["params"]["memory"] == "hbm_u280_banks2" and "memory" not in card["params"]


def test_append_refuses_a_memory_model_result_without_its_preset(tmp_path):
    import pytest

    f = tmp_path / "records.jsonl"
    sim = _rec("sim_rtl", "candidate", "u", {"n": 1})
    with pytest.raises(results.RecordError, match="params.memory"):
        results.append(f, sim)
    results.append(f, {**sim, "params": {"n": 1, "memory": "hbm_u280_banks2"}})
    results.append(f, _rec("model", "candidate", "u", {"n": 1}))  # study's own count
    assert len(results.load(f)) == 2


def test_memory_composes_with_clock_and_kind_in_fidelity(tmp_path, capsys):
    """results.md: across tiers the card side ignores memory, never the clock."""
    from agentsparse import cli

    rows = [_rec("sim_rtl", "candidate", "u", {"n": 1, "clk_mhz": 300, "memory": "a"},
                 value=0.6),
            _rec("sim_rtl", "candidate", "u", {"n": 1, "clk_mhz": 300, "memory": "b"},
                 value=0.3),
            _rec("fpga", "candidate", "u", {"n": 1, "clk_mhz": 250}, value=0.5)]
    assert results.fidelity(rows, "port_efficiency", "sim_rtl", "fpga") == []
    rows.append(_rec("fpga", "candidate", "u", {"n": 1, "clk_mhz": 300}, value=0.5))
    fid = results.fidelity(rows, "port_efficiency", "sim_rtl", "fpga")
    assert sorted((p["params"]["memory"], p["ratio"]) for p in fid) == [("a", 1.2),
                                                                           ("b", 0.6)]
    f = tmp_path / "records.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert cli.main(["results", "fidelity", "--records", str(f), "--metric",
                     "port_efficiency", "--low", "sim_rtl", "--high", "fpga", "--param",
                     "memory=b", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n"] == 1 and [r["params"]["memory"] for r in out["rows"]] == ["b"]


def test_stream_top_records_name_no_memory_model(tmp_path):
    """st_top streams from the bench: its records say no memory model ran,
    whatever preset is selected; a kernel run names the one it ran on."""
    from agentsparse.harness.memory_path.sim.memory import MEMORY_ENV
    from agentsparse.harness.stream import records as st_records

    (tmp_path / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n')
    counters = {k: 1 for k in ("busy_cycles", "in_beats", "out_beats", "latency_cycles",
                               "in_stall_cycles", "out_stall_cycles")}
    res = {"unit": "st_passthrough", "role": "baseline", "point": {}, "bit_exact": True,
           "mismatches": [], "counters": counters, "in_beats_per_cycle": 1.0,
           "out_beats_per_cycle": 1.0, "time_us": 1.0}  # an st_top result: no memory_model
    import os

    saved = os.environ.get(MEMORY_ENV)
    os.environ[MEMORY_ENV] = "hbm_u280"  # a preset selected for the session
    try:
        st_records.record_run(tmp_path, res, {"IN_W": 8}, tier="sim_rtl", tools={})
    finally:
        if saved is None:
            os.environ.pop(MEMORY_ENV, None)
        else:
            os.environ[MEMORY_ENV] = saved
    (rec,) = results.load(tmp_path)
    assert rec["params"]["memory"] == "none"
