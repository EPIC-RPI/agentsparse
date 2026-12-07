"""Tests of the memory-path golden models (one or more per golden function)."""

import pytest

from agentsparse.harness.memory_path.model import (
    adapter,
    checksum,
    config,
    consumer,
    counters,
    csr,
    drain,
    dup,
    index_gather,
    job,
    passthrough,
    unit_select,
    zip2,
)

P = config.params()
P512 = config.params({"BEAT_W": 512, "MAX_BURST": 64})


def test_params_derive_and_reject():
    assert P["BEAT_BYTES"] == 32 and P["BEATS_W"] == 5 and P["PAGE_BEATS"] == 128
    assert P512["BEAT_BYTES"] == 64 and P512["PAGE_BEATS"] == 64
    with pytest.raises(ValueError):
        config.params({"BEAT_W": 128})
    with pytest.raises(ValueError):
        config.params({"NOT_A_PARAM": 1})


def test_committed_header_is_current():
    assert config.check_committed()


def test_passthrough_requests_are_maximal_and_page_bounded():
    reqs, out = passthrough.run(bytes(range(256)) * 8, 64, P, base=0)
    assert reqs == [(i * 512, 16) for i in range(4)] and len(out) == 64 * 32
    reqs = passthrough.requests(20, P, base=4096 - 4 * 32)  # 4 beats before a page end
    assert reqs == [(4096 - 128, 4), (4096, 16)]
    assert passthrough.requests(0, P) == []


def test_index_gather_coalesces_only_adjacent_within_limits():
    p = P
    assert index_gather.runs([3, 4, 5, 9, 10, 2], 4, True, p) == [(3, 3), (9, 2), (2, 1)]
    assert index_gather.runs([3, 4, 5], 4, False, p) == [(3, 1), (4, 1), (5, 1)]
    # 16-beat cap at block 4: at most four blocks per request
    assert index_gather.runs(list(range(6)), 4, True, p) == [(0, 4), (4, 2)]
    # a block starting a page never joins its predecessor (block 1: page = 128 blocks)
    assert index_gather.runs([126, 127, 128, 129], 1, True, p) == [(126, 2), (128, 2)]
    image = bytes(range(256)) * 4  # 32 beats
    reqs, out = index_gather.run(image, [2, 0], 2, True, p)
    assert reqs == [(128, 2), (0, 2)] and out == image[128:192] + image[0:64]


def test_index_gather_prefetch_and_patterns():
    pf = index_gather.prefetch([0, 1, 32], 4, P, base=0x1000)
    assert pf == [(True, 0x1000, 0), (False, 0x1080, 1), (True, 0x1000 + 32 * 128, 32)]
    sc = index_gather.make_indices("scattered", 100, seed=3)
    assert len(set(sc)) == 100 and max(sc) < 400
    assert index_gather.make_indices("strided", 3, stride=5, start=1) == [1, 6, 11]
    assert index_gather.cfg_user(8, True) == 3 | 16
    with pytest.raises(ValueError):
        index_gather.cfg_user(3, False)


def test_index_gather_prefetch_timing():
    # start in cycle 0, first table read in cycle 1, four stages to the FIFO head
    assert index_gather.prefetch_head_cycles(3) == [5, 6, 7]
    assert index_gather.prefetch_head_cycles(0) == []


def test_checksum_is_order_sensitive():
    a, b = bytes([1] + [0] * 31), bytes([2] + [0] * 31)
    assert checksum.fletcher64(a + b, 32) != checksum.fletcher64(b + a, 32)
    assert checksum.fletcher64(b"", 32) == 0
    assert checksum.fold(bytes([1, 0, 0, 0, 1, 0, 0, 0])) == 0


def test_drain_bursts_tile_pages():
    assert drain.write_bursts(35, P, 4096) == [(4096, 16), (4096 + 512, 16), (4096 + 1024, 3)]
    assert drain.memory_after(bytes(64), P, 0) == {0: bytes(32), 32: bytes(32)}


def test_consumer_patterns():
    assert consumer.ready_pattern("sink", 0, 3) == [True] * 3
    pat = consumer.ready_pattern("throttled", 0x8000_0001, 33)
    assert [k for k, r in enumerate(pat) if r] == [0, 31, 32]
    assert consumer.ready_pattern("drain", 0, 4) is None
    assert consumer.accepted([True, True, False], [False, True, True]) == [1]


def test_counters_clear_and_window():
    trace = [{"start": True}, {"run": 1, "req_fire": 1, "req_beats": 4, "occupancy": 3},
             {"run": 0, "req_fire": 1}, {"run": 1, "rsp_fire": 1, "occupancy": 5}]
    c = counters.count(trace)
    assert c["busy_cycles"] == 2 and c["requests"] == 1 and c["beats_requested"] == 4
    assert c["occ_sum"] == 8 and c["occ_max"] == 5 and c["beats_delivered"] == 1


def test_counters_visible_two_cycles_late():
    trace = [{"start": True}, {"run": 1, "req_fire": 1, "req_beats": 4},
             {"run": 1, "req_fire": 1, "req_beats": 2}, {"run": 0}]
    assert counters.visible(trace, 2)["requests"] == 0  # the clear is still on its way
    assert counters.visible(trace, 3)["requests"] == 1
    assert counters.visible(trace, 4)["beats_requested"] == 6  # added after run fell
    assert counters.visible(trace + [{}] * 3, 7) == counters.count(trace)


def test_register_file():
    rf = csr.RegisterFile(P, 2)
    rf.write(csr.TBL_WADDR, 5)
    rf.write(csr.TBL_WDATA, 0x8000_0001)
    rf.write(csr.TBL_WDATA, 7)
    rf.write(csr.MODE, 0xFF)
    rf.write(csr.CTRL, 1)
    assert rf.table == {5: 0x8000_0001, 6: 7} and rf.read(csr.TBL_WADDR) == 7
    assert rf.read(csr.MODE) == 3 and rf.starts == 1
    assert rf.read(csr.MAGIC) == csr.MAGIC_VALUE
    assert rf.read(csr.counter_offset("requests") + 4, counters={"requests": 1 << 33}) == 2
    assert rf.read(0x7FC) == 0
    assert (rf.read(csr.GEOMETRY) >> 20) & 0xF == 2


def test_adapter_mapping():
    assert adapter.ar_stream([(1, 64, 4)]) == [(1, 64, 3)]
    mem = {0: 10, 32: 11, 64: 12}
    assert adapter.per_tag_order([(0, 32, 2), (1, 0, 1)], mem, P) == {0: [11, 12], 1: [10]}
    assert adapter.rsp_stream([(0, 5, True)]) == [(0, 5, True)]


def test_unit_select():
    assert unit_select.select(1, 2) == 1 and unit_select.select(5, 2) == 0


def test_job_check_and_expectations():
    j = passthrough.job({"beats": 40}, P)
    job.check(j, P)
    exp = job.expected_counters(j, P)
    assert exp["requests"] == 3 and exp["beats_delivered"] == 40 and exp["out_beats"] == 40
    bad = passthrough.job({"beats": 4}, P)
    bad.requests = [(4096 - 32, 2)]
    with pytest.raises(ValueError):
        job.check(bad, P)
    d = job.derived({"busy_cycles": 100, "beats_delivered": 50, "requests": 5,
                     "out_beats": 50, "occ_sum": 300}, P)
    assert d["port_efficiency"] == 0.5 and d["beats_per_request"] == 10
    assert d["gbps"] == pytest.approx(50 * 32 / (100 / 300e6) / 1e9)


def test_zip2_issue_per_stream_and_run_interleaves():
    reqs = zip2.issue(20, 2, 3, P, base=0x1000)
    assert reqs[0] == [(0x1000, 16), (0x1000 + 512, 4)]
    assert reqs[1] == [(0x1000 + 3 * 4096, 16), (0x1000 + 3 * 4096 + 512, 4)]
    image = bytes(range(256)) * 64  # 16 KiB
    _, out = zip2.run(image, 2, 2, 1, P)
    bb = P["BEAT_BYTES"]
    assert out == image[:bb] + image[4096:4096 + bb] + image[bb:2 * bb] + \
        image[4096 + bb:4096 + 2 * bb]
    four = zip2.issue(4, 4, 1, P)
    assert [r[0][0] for r in four.values()] == [0, 4096, 8192, 12288]


def test_dup_run_doubles_every_beat():
    image = bytes(range(64))  # two 32-byte beats
    reqs, out = dup.run(image, 2, P)
    assert reqs == [(0, 2)] and out == image[:32] * 2 + image[32:] * 2
