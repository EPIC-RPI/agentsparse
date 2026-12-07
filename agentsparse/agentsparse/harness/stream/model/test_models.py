"""Tests of the stream-harness golden models (one or more per golden function)."""

import pytest

from agentsparse.harness.memory_path.model import config as mp_config
from agentsparse.harness.stream.model import (
    checksum,
    config,
    counters,
    feed,
    job,
    passthrough,
    rle,
    traffic,
    words,
)

P = config.params()
P_RLE = config.params({"IN_W": 8, "OUT_W": 16})
MP = mp_config.params()


def test_params_derive_and_reject():
    assert P["IN_BYTES"] == 4 and P["OUT_BYTES"] == 8 and P["OUT_FOLDS"] == 2
    for bad in ({"IN_W": 12}, {"IN_W": 24, "OUT_W": 32}, {"OUT_W": 2048}, {"NOPE": 1}):
        with pytest.raises(ValueError):
            config.params(bad)


def test_committed_header_is_current():
    assert config.check_committed()


def test_recut_packs_serialises_and_pads():
    assert words.recut([1, 2, 3], 8, 16) == [0x0201, 0x03]
    assert words.recut([0x0201], 16, 8) == [1, 2]
    assert words.recut([5, 6], 32, 32) == [5, 6]


def test_fletcher_folds_wide_words_and_sees_order():
    assert checksum.fold(0x1_0000_0002, 64) == 3
    a, b = checksum.fletcher([1, 2], 32), checksum.fletcher([2, 1], 32)
    assert a != b and a & 0xFFFFFFFF == b & 0xFFFFFFFF == 3


def test_counters_trace_job_and_latency():
    cyc = [{"start": 1}, {"in_fire": 1}, {"in_fire": 1}, {"out_fire": 1, "in_stall": 1},
           {"out_fire": 1, "out_last": 1, "out_stall": 0}, {"in_fire": 1}]
    tr = counters.trace(cyc)
    assert [t["run"] for t in tr] == [False, True, True, True, True, False]
    assert [t["done"] for t in tr] == [False] * 5 + [True]
    c = counters.count(cyc)
    assert c == {"busy_cycles": 4, "in_beats": 2, "out_beats": 2, "in_stall_cycles": 1,
                 "out_stall_cycles": 0, "latency_cycles": 2}


def test_traffic_patterns():
    assert traffic.offer_pattern("pattern", 4, pattern=0b0101) == [True, False, True, False]
    assert traffic.ready_pattern("sink", 3) == [True] * 3
    r = traffic.ready_pattern("check", 200, prob=0.5, seed=1)
    assert r == traffic.ready_pattern("check", 200, prob=0.5, seed=1) and 50 < sum(r) < 150
    with pytest.raises(ValueError):
        traffic.offer_pattern("bursty", 3)


def test_passthrough_run_and_timing():
    assert passthrough.run([1, 2, 3], P) == [2 << 32 | 1, 3]
    assert passthrough.latency(1, P) == 3 and passthrough.latency(9, P) == 4
    assert passthrough.cycles(10, P) == 13
    narrow = config.params({"IN_W": 64, "OUT_W": 16})
    assert passthrough.cycles(10, narrow) == 41 and passthrough.latency(10, narrow) == 1


def test_rle_runs_and_count_limit():
    assert rle.run([7, 7, 7, 9], P_RLE) == [3 << 8 | 7, 1 << 8 | 9]
    assert rle.run([4] * 300, P_RLE) == [255 << 8 | 4, 45 << 8 | 4]
    assert rle.run([1], P_RLE) == [1 << 8 | 1]
    with pytest.raises(ValueError):
        rle.run([1], config.params({"IN_W": 32, "OUT_W": 32}))
    frame = rle.runs_frame(1000, 4.0, 16, 3)
    assert len(frame) == 1000 and 150 < len(rle.run(frame, P)) < 350


def test_jobs_are_consistent():
    j = rle.job({"n": 500, "mean_run": 3}, P)
    job.check(j, P)
    assert j.expected == rle.run(j.words, P) and job.expected_counters(j)["in_beats"] == 500
    b = passthrough.job({"n": 64, "seed": 2}, P)
    assert b.point == {"n": 64, "seed": 2} and len(b.expected) == 32
    d = job.derived({"busy_cycles": 100, "in_beats": 50, "out_beats": 25,
                     "latency_cycles": 3}, P)
    assert d["in_beats_per_cycle"] == 0.5 and d["out_beats_per_cycle"] == 0.25


def test_feed_run_recuts_both_sides():
    image = bytes(range(64))  # two 256-bit beats
    reqs, unit_in, out = feed.run(image, 2, [0xAB, 0xCD], MP, P)
    assert reqs == [(0, 2)] and len(unit_in) == 16
    assert unit_in[0] == int.from_bytes(image[:4], "little")
    assert len(out) == 32 and out[:16] == (0xAB).to_bytes(8, "little") + (0xCD).to_bytes(8,
                                                                                      "little")
    with pytest.raises(ValueError):
        feed.check_widths(mp_config.params({"OUT_BEATS": 2}), P)


def test_frame_sizes_and_multi_frame_output():
    assert feed.frame_sizes(13, 4) == [4, 4, 4, 1]
    assert feed.frame_sizes(8, 0) == [8] and feed.frame_sizes(5, 9) == [5]
    assert feed.frame_sizes(0, 4) == []
    out = feed.kernel_output([[1], [2, 3]], MP, P)  # each frame re-cut on its own
    assert len(out) == 2 * MP["BEAT_BYTES"]


def test_source_loads_table_then_gates_by_pattern():
    cyc = [{"start": True}, {"tbl_data": 7}, {"tbl_data": 0xAAAAAAAA}] + \
        [{"b_valid": True, "g_ready": True}] * 4
    out = feed.source(cyc)
    assert [o["tbl_addr"] for o in out[:3]] == [0, 1, 0]
    assert out[3]["frame_beats"] == 7
    assert [o["g_valid"] for o in out[3:]] == [False, True, False, True]
    held = feed.source(cyc[:3] + [{"b_valid": True, "g_ready": False}] * 3)
    assert [o["g_valid"] for o in held[3:]] == [False, True, True]  # offered, then held


def test_status_window_reads():
    from agentsparse.harness.stream.model import status

    cnt = {n: k + 1 for k, n in enumerate(config.COUNTERS)}
    stat = status.stat_vector(cnt, 0xABCDEF, P)
    assert status.read(P["STAT_BASE"], stat, P) == P["STAT_MAGIC"]
    assert status.read(status.counter_offset("latency_cycles"), stat, P) == 6
    assert status.read(status.CHECKSUM, stat, P) == 0xABCDEF
    assert status.read(0x40, stat, P) is None
