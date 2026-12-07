"""The stream harness without a simulator: golden models, header mirror, generated tops,
job protocol (the kernel slot job included), the replay source on a real capture, records
and pairing, the harness registry, the starter and the kernel's build preparation."""

import json
from pathlib import Path

import pytest

from agentsparse import harness, results
from agentsparse.harness.memory_path.model import config as mp_config
from agentsparse.harness.stream import kernel, records
from agentsparse.harness.stream.fpga import build
from agentsparse.harness.stream.host import protocol
from agentsparse.harness.stream.model import capture, config, passthrough, rle
from agentsparse.harness.stream.model.test_models import *  # noqa: F403
from agentsparse.harness.stream.sim.run import expand

P = config.params()
FIX = Path(__file__).parent / "fixtures" / "bridge"


def test_registry_knows_the_stream_harness():
    assert "stream" in harness.harness_names()
    assert harness.parameter_macros("stream")["ST_IN_W"] == "IN_W"
    assert harness.default_baseline("stream") == "st_passthrough"


def test_generated_tops_are_structural_and_marked():
    top = kernel.generate_top("st_rle")
    assert "GENERATED" in "\n".join(top.splitlines()[:3])
    assert "st_rle u_unit (" in top and "st_wrap u_wrap (" in top
    slot = kernel.generate_slot("st_rle")
    assert "module st_slot_st_rle" in slot and ".u_in_valid(s_in_valid)" in slot
    assert "output logic [`MP_TBL_AW-1:0] tbl_addr" in slot


def test_write_kernel_wires_slots_into_the_memory_path_top(tmp_path):
    gen = kernel.write_kernel(tmp_path, ["st_passthrough", "st_rle"])
    top = Path(gen["top_file"]).read_text()
    assert "st_slot_st_rle u_unit2" in top and "mp_passthrough u_unit0" in top
    assert all(Path(s).is_file() for s in gen["sources"])
    with pytest.raises(ValueError):
        kernel.write_kernel(tmp_path, ["st_rle"], mp_overrides={"OUT_BEATS": 2})


def test_slot_job_is_the_stream_job_in_beats(monkeypatch):
    monkeypatch.setenv(protocol.ENV_PARAMS, json.dumps({"IN_W": 32, "OUT_W": 64}))
    mp = mp_config.params()
    j = protocol.slot_job({"st_unit": "st_rle", "n": 64, "mean_run": 3}, mp)
    st = rle.job({"n": 64, "mean_run": 3}, P)
    assert j.unit == "st_slot_st_rle" and j.cfg_len == 8 and j.requests == [(0, 8)]
    assert len(j.expected) % 32 == 0 and j.expected[:8] == st.expected[0].to_bytes(8, "little")
    with pytest.raises(ValueError, match="whole"):
        protocol.slot_job({"st_unit": "st_rle", "n": 63}, mp)


def test_judge_lists_every_mismatch():
    job = passthrough.job({"n": 8}, P)
    raw = {"counters": {"busy_cycles": 10, "in_beats": 8, "out_beats": 4,
                        "in_stall_cycles": 0, "out_stall_cycles": 0, "latency_cycles": 3},
           "checksum": job.checksum(P)}
    good = protocol.judge(job, raw, P, out=job.expected, lasts=[3])
    assert good["bit_exact"] and good["in_beats_per_cycle"] == 0.8
    bad = protocol.judge(job, {**raw, "checksum": 1}, P, out=job.expected[::-1], lasts=[0])
    assert not bad["bit_exact"] and len(bad["mismatches"]) == 3


def test_replay_source_packs_a_capture():
    words, name = capture.words(FIX / "l10_subset", P, limit=100)
    assert len(words) == 100 and name.startswith("capture:l10_subset:input_int")
    flat, bits, _ = capture.elements(FIX / "l10_subset")
    assert bits == 8 and words[0] == sum((int(e) & 0xFF) << (8 * i)
                                         for i, e in enumerate(flat[:4]))
    with pytest.raises(ValueError, match="64-bit"):  # output_int is int64: wider than IN_W
        capture.words(FIX / "l10_subset", P, role="output")
    j = rle.job({"capture": str(FIX / "l10_subset"), "limit": 50}, P)
    assert j.workload and len(j.words) == 50


def test_records_pair_unit_and_baseline(tmp_path):
    (tmp_path / "study.toml").write_text('[study]\nname = "s"\nvisibility = "open"\n'
                                         'flavor = "rtl"\ntop = "u"\n[harness]\n'
                                         'name = "stream"\n')
    runs = []
    for unit, role, paired in (("st_rle", "candidate", False),
                               ("st_passthrough", "baseline", True)):
        runs.append({"unit": unit, "role": role, "paired": paired, "point": {"n": 9},
                     "traffic": {"source": "full", "consumer": "sink"}, "bit_exact": True,
                     "mismatches": [], "protocol_violations": [], "workload": None,
                     "counters": {"busy_cycles": 10, "in_beats": 9, "out_beats": 3 + paired,
                                  "in_stall_cycles": 0, "out_stall_cycles": 0,
                                  "latency_cycles": 2},
                     "in_beats_per_cycle": 0.9, "out_beats_per_cycle": 0.3 + 0.1 * paired})
    params = records.paired_params(runs, P)
    assert params[0] == params[1] and params[0]["IN_W"] == 32
    for r, prm in zip(runs, params, strict=True):
        records.record_run(tmp_path, r, prm, tier="sim_rtl", tools={})
    rows = results.load(tmp_path)
    pairs = results.vs_baseline(rows, "out_beats_per_cycle", tier="sim_rtl")
    assert len(pairs) == 1 and pairs[0]["ratio"] == pytest.approx(0.75)


def test_expand_adds_paired_baselines():
    runs = expand([{"unit": "st_rle", "point": {"n": 4}, "with_baseline": True,
                    "consumer": "check"}, {"unit": "st_passthrough"}])
    assert [(r["build"], r["role"]) for r in runs] == [
        ("st_rle", "candidate"), ("st_passthrough", "baseline"),
        ("st_passthrough", "baseline")]
    assert runs[1]["as_baseline"] and runs[1]["consumer"] == "check"


def test_starter_writes_a_stream_unit(tmp_path):
    from agentsparse.harness.stream import starter

    (tmp_path / "study.toml").write_text('[study]\nname = "my codec"\n\n[harness]\n'
                                         'name = "stream"\nbaseline = "st_passthrough"\n')
    (tmp_path / "walkthrough.md").write_text("# w\n")
    out = starter.init(tmp_path, "my_codec")
    rtl = (tmp_path / "hw" / "rtl" / "my_codec.sv").read_text()
    assert "module my_codec" in rtl and "Golden:     model/my_codec.py::run" in rtl
    assert "Golden-timing" not in rtl
    assert 'unit     = "my_codec"' in (tmp_path / "study.toml").read_text()
    assert (tmp_path / "hw" / "rtl" / "gen" / "st_params.svh").read_text() == \
        config.header_text(P)
    assert "## my_codec" in (tmp_path / "walkthrough.md").read_text()
    assert len(out["written"]) == 7 and starter.init(tmp_path, "my_codec")["kept"]


def test_card_prepare_writes_the_memory_path_build_files(tmp_path):
    prep = build.card_prepare(tmp_path / "card", units=["st_rle"])
    assert prep["units"] == ["mp_passthrough", "st_slot_st_rle"]
    assert Path(prep["build_dir"], "link.cfg").is_file()
    assert prep["harness"] == "stream" and prep["stream_units"] == ["st_rle"]
    top = Path(prep["build_dir"], "gen", "st_krnl.sv").read_text()
    assert "st_axil_rd u_status" in top and ".st_stat(st_stat[`ST_STAT_W*1+:`ST_STAT_W])" in top
    assert any(s.endswith("st_mp_feed.sv") for s in prep["sources"])


STREAM_FIX = Path(__file__).parent / "fixtures" / "stream"
KUNITS = ["mp_passthrough", "st_slot_st_passthrough", "st_slot_st_rle", "st_slot_st_starter"]


def test_slot_costs_from_the_routed_reports():
    """Captured from the first stream bitstream's routed checkpoint: the memory-path report
    (depth 3) stops at the slots, which is what broke `asp deploy cost`; the deep report
    (slot_util.tcl, depth 5) has each slot's unit, feed and counters."""
    from agentsparse.harness.stream.fpga import cost

    with pytest.raises(ValueError, match="not deep enough"):
        cost.slot_costs((STREAM_FIX / "kernel_util_hier_routed.rpt").read_text(), KUNITS)
    slots = cost.slot_costs((STREAM_FIX / "slot_util_hier_routed.rpt").read_text(), KUNITS)
    assert set(slots) == {"st_passthrough", "st_rle", "st_starter"}
    assert slots["st_rle"]["unit"]["lut"] == 452 and slots["st_rle"]["unit"]["ff"] == 1028
    assert slots["st_passthrough"]["slot"]["lut"] == 1295
    assert slots["st_passthrough"]["feed"]["lut"] == 261 and slots["st_rle"]["wrap"]["ff"] == 451
