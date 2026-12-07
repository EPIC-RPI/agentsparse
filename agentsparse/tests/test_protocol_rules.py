"""The protocol rules of agentsparse.harness.lib.protocol, simulator-free: each rule passes a
clean sequence and catches its planted violation (the same rules run inside simulations
through lib/monitor.py; tests/test_stream_sim.py plants violations in real RTL)."""

from agentsparse.harness.lib.protocol import FifoRule, ReqRspRule, StreamRule


def _stream(seq):
    r = StreamRule("s")
    for k, (v, rd, data, last) in enumerate(seq):
        r.step(k, v, rd, (data,), last)
    return [x.rule for x in r.violations]


def test_stream_clean_with_stalls():
    assert _stream([(1, 0, 5, 0), (1, 0, 5, 0), (1, 1, 5, 0), (0, 0, 9, 1), (1, 1, 7, 1)]) == []


def test_stream_v1_valid_dropped_while_stalled():
    assert _stream([(1, 0, 5, 0), (0, 0, 5, 0)]) == ["V1"]


def test_stream_v2_payload_changed_while_stalled():
    assert _stream([(1, 0, 5, 0), (1, 1, 6, 0)]) == ["V2"]


def test_stream_v3_last_changed_while_stalled():
    assert _stream([(1, 0, 5, 0), (1, 1, 5, 1)]) == ["V3"]


def _rr(events, **kw):
    r = ReqRspRule(**kw)
    idle = {"req_valid": 0, "req_ready": 1, "req_addr": 0, "req_beats": 1, "req_tag": 0,
            "rsp_valid": 0, "rsp_ready": 1, "rsp_tag": 0, "rsp_last": 0, "rsp_data": 0}
    for k, ev in enumerate(events):
        r.step(k, **{**idle, **ev})
    return r, [x.rule for x in r.violations]


def _req(addr, beats, tag=0):
    return {"req_valid": 1, "req_addr": addr, "req_beats": beats, "req_tag": tag}


def _rsp(tag, last, data=0):
    return {"rsp_valid": 1, "rsp_tag": tag, "rsp_last": last, "rsp_data": data}


def test_reqrsp_clean_two_tags_interleaved():
    r, v = _rr([_req(0, 2, 0), _req(64, 1, 1), _rsp(1, 1), _rsp(0, 0), _rsp(0, 1)])
    assert v == [] and r.pending() == {}


def test_reqrsp_r1_response_without_request():
    assert _rr([_rsp(2, 1)])[1] == ["R1"]


def test_reqrsp_r2_last_misplaced():
    assert _rr([_req(0, 3), _rsp(0, 0), _rsp(0, 1)])[1] == ["R2"]  # early
    assert _rr([_req(0, 2), _rsp(0, 0), _rsp(0, 0)])[1] == ["R2"]  # missing


def test_reqrsp_r3_r4_request_shape():
    assert _rr([_req(0, 17)], max_burst=16)[1] == ["R3"]
    assert _rr([_req(4096 - 64, 4)], page_bytes=4096, beat_bytes=32)[1] == ["R4"]


def test_reqrsp_r5_data_out_of_request_order():
    mem = {a: a // 32 for a in range(0, 1024, 32)}.__getitem__
    ok = _rr([_req(0, 1), _req(64, 1), _rsp(0, 1, 0), _rsp(0, 1, 2)], beat_bytes=32,
             expect=mem)[1]
    swapped = _rr([_req(0, 1), _req(64, 1), _rsp(0, 1, 2), _rsp(0, 1, 0)], beat_bytes=32,
                  expect=mem)[1]
    assert ok == [] and swapped == ["R5", "R5"]


def test_reqrsp_holds_stream_rules_too():
    _, v = _rr([{**_req(0, 2), "req_ready": 0}, {**_req(32, 2), "req_ready": 1}])
    assert v == ["V2"]


def _fifo(events, depth=2, credit=False):
    f = FifoRule("f", depth, credit=credit)
    idle = {"push_valid": 0, "push_ready": 1, "push_data": 0, "pop_valid": 0,
            "pop_ready": 0, "pop_data": 0, "count": None}
    for k, ev in enumerate(events):
        f.step(k, **{**idle, **ev})
    return [x.rule for x in f.violations]


def test_fifo_clean_in_order():
    assert _fifo([{"push_valid": 1, "push_data": 1, "count": 0},
                  {"push_valid": 1, "push_data": 2, "count": 1},
                  {"pop_valid": 1, "pop_ready": 1, "pop_data": 1, "count": 2},
                  {"pop_valid": 1, "pop_ready": 1, "pop_data": 2, "count": 1}]) == []


def test_fifo_f1_overflow():
    assert _fifo([{"push_valid": 1}] * 3) == ["F1"]


def test_fifo_f2_underflow():
    assert _fifo([{"pop_valid": 1, "pop_ready": 1}]) == ["F2"]


def test_fifo_f3_wrong_word():
    assert _fifo([{"push_valid": 1, "push_data": 1},
                  {"pop_valid": 1, "pop_ready": 1, "pop_data": 9}]) == ["F3"]


def test_fifo_f4_count_disagrees():
    assert _fifo([{"push_valid": 1, "count": 0}, {"count": 2}]) == ["F4"]


def test_fifo_f5_credit_push_refused():
    ev = [{"push_valid": 1, "push_ready": 0}]
    assert _fifo(ev, credit=True) == ["F5"] and _fifo(ev) == []
