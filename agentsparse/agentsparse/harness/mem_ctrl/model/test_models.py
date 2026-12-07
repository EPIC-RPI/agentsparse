"""Tests of the mem-ctrl golden models, the timing sets and the DRAM device model's timing
checker (pure Python). Collected by tests/test_mem_ctrl_model.py."""

from __future__ import annotations

import dataclasses
import random

import pytest

from agentsparse.harness.mem_ctrl.model import (
    addr_map,
    bank,
    chan,
    cmd,
    config,
    counters,
    dram,
    queue,
    rd_mask,
    rdpath,
    refresh,
    sched,
    slots,
    split,
    timers,
    timing,
)


@pytest.fixture(scope="module")
def p():
    return config.params()


def test_timing_sets_load_and_cite():
    assert set(timing.names()) >= {"hbm2_u280", "hbm2_u280_gem5", "hbm3_r21", "hbm3_gem5",
                                   "ddr5_4800_r21", "ddr5_4800_micron"}
    for name in timing.names():
        ts = timing.load(name)
        assert ts.status in timing.STATUSES
        assert (ts.status == "u280") == (name == "hbm2_u280")
        config.params({"TIMING": name})  # every set makes a controller
    u = timing.load("hbm2_u280")
    assert u.ck["REFI"] == 3510 and u.ck["CL"] == 13 and u.ck["RFC"] == 235
    assert abs(u.peak_gbps - 14.4) < 0.01  # PG276's per-PC peak


def test_committed_header_is_current():
    assert config.check_committed()


def test_u280_address_map(p):
    # profile section 3: addr[5] BG0, [10:6] column, [12:11] bank, [13] BG1, [27:14] row
    f = addr_map.decode((5 << 14) | (1 << 13) | (2 << 11) | (7 << 6) | (1 << 5), p)
    assert f == addr_map.Fields(bg=3, ba=2, row=5, col=7)
    assert addr_map.decode(16 * 1024, p).row == 1 and addr_map.decode(32, p).bg == 1
    rng = random.Random(1)
    for name in ("u280", "rbc"):
        q = config.params({"ADDR_MAP": name})
        for _ in range(200):
            a = rng.getrandbits(q["DEV_AW"]) & ~31
            assert addr_map.encode(addr_map.decode(a, q), q) == a


def test_timer_trace():
    ins = [(1, 1), (0, 0), (0, 0), (0, 0), (0, 0)]
    assert [ok for ok, _ in timers.timer_trace(ins, 3)] == [True, False, False, True, True]
    assert [n for _, n in timers.timer_trace(ins, 3)] == [False, False, True, True, True]
    assert timers.timer_trace([(1, 1), (0, 0)], 1) == [(True, True), (True, True)]

def test_bank_trace(p):
    idle = dict(act_fire=0, pre_fire=0, prea_fire=0, rd_fire=0, row_pend=0, rd_pend=0,
                row_bank=0, act_row=0, rd_bank=0)
    ins = [dict(idle, act_fire=1, row_pend=1, act_row=9)] + [idle] * (p["T_RAS"] + 2)
    out = bank.bank_trace(ins, p)
    assert out[0]["open_n"] and not out[0]["rd_ok_n"]  # predicted: open, RCD running
    assert out[1]["open"] and out[1]["row"] == 9 and not out[1]["rd_ok"]
    assert out[p["T_RCD"]]["rd_ok"] and not out[p["T_RCD"] - 1]["rd_ok"]
    assert out[p["T_RCD"] - 1]["rd_ok_n"]  # the prediction is one cycle ahead
    assert out[p["T_RAS"]]["pre_ok"] and not out[p["T_RAS"] - 1]["pre_ok"]

def test_chan_faw_and_rrd(p):
    idle = dict(act_fire=0, rd_fire=0, ref_fire=0, act_pend=0, rd_pend=0, ref_pend=0,
                act_bg=0, rd_bg=0)
    out = chan.chan_trace([dict(idle, act_fire=1, act_pend=1), idle, idle], p)
    assert out[0]["act_ok_bg_n"] == 0 and out[1]["act_ok_bg"] == 0  # RRD_S > 1

def test_refresh_trace(p):
    full = (1 << p["NB"]) - 1
    n = p["T_REFI"] + 5
    ins = [dict(bank_open=0, bank_pre_ok=0, bank_act_ok=full, ref_ok=1)] * n
    out = refresh.refresh_trace(ins, p)
    refs = [k for k, o in enumerate(out) if o["cmd_valid"] and o["cmd_ref"]]
    assert refs == [p["T_REFI"] + 1]  # due at REFI-1, CLOSE, WAIT then REF


def test_cmd_single_bus_column_wins():
    q = config.params({"TIMING": "ddr5_4800_r21"})
    x = dict(c_v=1, c_bank=1, c_col=2, r_v=1, r_bank=5, r_row=4, bank_open=0, bank_act_ok=-1,
             bank_rd_ok=-1, bank_pre_ok=-1, act_ok_bg=-1, rd_ok_bg=-1, ref_valid=0,
             ref_is_ref=0, busy=0)
    one, two = cmd.arbitrate(x, q), cmd.arbitrate(x, config.params())
    assert one["row_valid"] == 0 and one["cmd_ev"] >> q["EV_YIELD"] & 1
    assert two["row_valid"] == 1 and not two["cmd_ev"] >> q["EV_DROP"] & 1

def test_pick_oldest():
    assert sched.pick_oldest(0b1001, 2, 4) == (True, 3)
    assert sched.pick_oldest(0b0001, 2, 4) == (True, 0)
    assert sched.pick_oldest(0, 2, 4) == (False, 2)


def test_schedule_hit_first_and_fcfs(p):
    d, nb = p["QUEUE_DEPTH"], p["NB"]
    s = dict(wait_vec=0b11, hit_vec=0b10, e_bank=[1, 0] + [0] * (d - 2),
             e_row=[3, 5] + [0] * (d - 2), e_col=[0, 2] + [0] * (d - 2), e_slot=list(range(d)),
             head=0, bank_open_n=1, bank_act_ok_n=(1 << nb) - 2, bank_rd_ok_n=1,
             bank_pre_ok_n=0, act_ok_bg_n=0xF, rd_ok_bg_n=0xF, hit_waiting=1, old_valid=1,
             old_idx=0, old_bank=1, old_conflict=0, block=0, issuing_v=0, issuing_idx=0)
    fr = sched.schedule(s, p)
    assert fr["col_v"] and fr["col_idx"] == 1  # the younger row hit goes first
    assert fr["row_v"] and fr["row_idx"] == 0
    assert not sched.schedule(dict(s, issuing_v=1, issuing_idx=1), p)["col_v"]  # issuing now
    fc = sched.schedule(s, config.params({"SCHED": "fcfs"}))
    assert not fc["col_v"] and fc["row_idx"] == 0
    assert sched.first_set(0b1000, 8) == (True, 3) and sched.first_set(0, 8) == (False, 0)
    assert sched.oldest_wait_bound(p) < 2000

def test_queue_order(p):
    z = dict(in_valid=0, in_bank=0, in_row=0, in_col=0, in_reuse=0, in_slot=0, room=1,
             col_fire=0, col_idx=0, row_fire=0, row_idx=0, done_valid=0, done_slot=0)
    ins = [dict(z, in_valid=1, in_bank=3, in_slot=p["QUEUE_DEPTH"]), dict(z, col_fire=1),
           dict(z, done_valid=1, done_slot=p["QUEUE_DEPTH"]), z, z]
    out = queue.queue_trace(ins, p)
    assert out[1]["wait_vec"] == 1 and out[2]["wait_vec"] == 0 and out[1]["e_bank"][0] == 3
    assert out[3]["retire"] == 1 and out[4]["count"] == 0
    assert queue.queue_trace([dict(z, in_valid=1, room=0)], p)[0]["in_ready"] == 0

def test_split_slots_mask_and_return(p):
    txs = split.split(0x40, 3, 2, p)
    assert txs == [(2, 2, False), (3, 2, False), (4, 2, True)]
    assert all(not r for *_, r in slots.req_pass(txs))
    assert [r for *_, r in slots.req_dedup([(1, 0, 1), (1, 0, 1), (2, 0, 1)], 1)] == \
        [False, True, False]
    beat = bytes(range(32))
    assert rd_mask.mask_beat(beat, 0, p) == beat
    assert rd_mask.mask_beat(b"\xff\xff" * 16, 4, p) == b"\xf0\xff" * 16
    assert rd_mask.mask_beat(beat, 16, p) == bytes(32)
    assert rdpath.return_stream([(b"a", 0, 0), (None, 1, 1)]) == [(b"a", 0, 0), (b"a", 1, 1)]
    assert rdpath.track([3, 1], [b"x"]) == [(3, b"x")]


def test_counters_trace(p):
    z = dict(clear=0, cmd_ev=0, col_first=0, row_first=0, occ=0, req_valid=0, req_ready=0,
             rsp_valid=0, rsp_ready=0)
    ev = 1 << p["EV_RD"] | 1 << p["EV_DROP"]
    out = counters.counters_trace([dict(z, cmd_ev=ev, col_first=1, occ=3), z], p)
    c = dict(zip(config.COUNTERS, out[1], strict=True))
    assert c["row_hits"] == 1 and c["cmd_rd"] == 1 and c["occ_sum"] == 3 and c["occ_max"] == 3
    assert c["sched_drops"] == 1


def test_hits_policy_and_port(p):
    from agentsparse.harness.mem_ctrl.model import hits, policy, port

    d, nb = p["QUEUE_DEPTH"], p["NB"]
    x = dict(alloc=1, alloc_idx=2, alloc_bank=1, alloc_row=7, bank_open=0b10,
             bank_row=[0, 7] + [0] * (nb - 2), act_fire=1, pre_fire=0, prea_fire=0,
             cmd_bank=0, cmd_row=4, e_bank=[0] * d, e_row=[4, 5] + [0] * (d - 2))
    h = hits.hits_step([0] * d, x)
    assert h[0] == 1 and h[1] == 0 and h[2] == 1  # opened row 4 of bank 0; alloc hit
    o = policy.policy(dict(wait_vec=0b110, hit_vec=0b100, e_bank=[0, 3, 2] + [0] * (d - 3),
                           head=0, bank_open=0b1000), p)
    assert o["old_idx"] == 1 and o["old_conflict"] == 1 and o["hit_waiting"] == 0b100
    q = config.params({"PORT_LIMIT": 1, "PORT_DELAY": 3})
    z = dict(up_req_valid=1, dn_req_ready=1, dn_rsp_valid=0, dn_rsp_data=0, dn_rsp_tag=0,
             dn_rsp_last=0, up_rsp_ready=1)
    t = port.port_trace([z, z, dict(z, dn_rsp_valid=1, dn_rsp_last=1, dn_rsp_data=9), z, z, z, z],
                        q)
    assert [o["up_req_ready"] for o in t[:2]] == [1, 0]  # one request at most
    assert [o["up_rsp_valid"] for o in t] == [0, 0, 0, 0, 0, 1, 0]  # three cycles late

# -- the device model's checker -------------------------------------------------------------


def _dev(name="hbm2_u280", **ck):
    """A device of timing set ``name``, with constraints overridden by ``ck`` so each one
    can be made the binding one."""
    q = config.params({"TIMING": name})
    ts = timing.load(name)
    ts = dataclasses.replace(ts, ck={**ts.ck, **ck})
    return dram.Dram(ts, q, refresh_required=False), q


def test_device_accepts_a_legal_sequence_and_returns_data():
    d, q = _dev()
    ck = d.ts.ck
    d.load(0, bytes(range(32)))
    d.act(0, 0, 0)
    d.rd(ck["RCD"], 0, 0)
    due = ck["RCD"] + ck["CL"] + ck["BL"]
    assert all(d.tick(c) is None for c in range(due))
    assert d.tick(due) == bytes(range(32))
    d.pre(max(ck["RAS"], ck["RCD"] + ck["RTP"]), 0)


@pytest.mark.parametrize("case", ["RCD", "RP", "RC", "RAS", "RTP", "CCD_L", "RRD_S", "FAW",
                                  "RFC", "closed", "bus", "refresh"])
def test_device_catches_each_violation(case):
    # FAW and RC are made binding (HBM2's FAW 14 is under 4 x RRD_S 16, its RC = RAS + RP)
    d, q = _dev(**({"RRD_S": 1, "RRD_L": 1} if case == "FAW" else {}),
                **({"RC": 60} if case == "RC" else {}))
    ck = d.ts.ck
    with pytest.raises(dram.TimingViolation):
        if case == "RCD":
            d.act(0, 0, 0)
            d.rd(ck["RCD"] - 1, 0, 0)
        elif case == "RAS":
            d.act(0, 0, 0)
            d.pre(ck["RAS"] - 1, 0)
        elif case == "RP":
            d.act(0, 0, 0)
            d.pre(ck["RAS"], 0)
            d.act(ck["RAS"] + ck["RP"] - 1, 0, 1)
        elif case == "RC":
            d.act(0, 0, 0)
            d.pre(ck["RAS"], 0)
            d.act(ck["RC"] - 1, 0, 1)
        elif case == "RTP":
            d.act(0, 0, 0)
            t = ck["RAS"]
            d.rd(t, 0, 0)
            d.pre(t + ck["RTP"] - 1, 0)
        elif case == "CCD_L":
            d.act(0, 0, 0)
            d.act(ck["RRD_L"], 1, 0)  # same bank group (banks 0 and 1)
            t = ck["RRD_L"] + ck["RCD"]
            d.rd(t, 0, 0)
            d.rd(t + ck["CCD_L"] - 1, 1, 0)
        elif case == "RRD_S":
            d.act(0, 0, 0)
            d.act(ck["RRD_S"] - 1, 4, 0)  # another bank group
        elif case == "FAW":
            for t, b in enumerate((0, 4, 8, 12)):
                d.act(t, b, 0)
            d.act(ck["FAW"] - 1, 1, 0)
        elif case == "RFC":
            d.ref(0)
            d.act(ck["RFC"] - 1, 0, 0)
        elif case == "closed":
            d.rd(0, 0, 0)
        elif case == "bus":
            d.act(0, 0, 0)
            d.act(0, 4, 0)
        elif case == "refresh":
            d.refresh_required = True
            d.tick(ck["REFI"] * 2)


def test_device_single_bus():
    d, q = _dev("ddr5_4800_r21")
    d.act(0, 0, 0)
    with pytest.raises(dram.TimingViolation):
        d.rd(0, 1, 0)
