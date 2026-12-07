"""cocotb test of op_wr_pair (op_wr_sr_gate in front of op_wr_adapter, both property files
bound live): a unit that shows a beat before its burst's request is taken (legal: the
adapter takes a beat only once its burst's AW was), with soft-reset holds landing at random
cycles, on an AXI slave with random AW/W back-pressure and B latency. The live assertions
judge the stream between the gate and the adapter; here the AXI side is checked on its own:
every AW gets exactly its beats, WLAST on the last."""

import os
import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.tb.common import start_clock_and_reset

IN = ("hold", "u_wr_valid", "u_wr_addr", "u_wr_beats", "u_wr_dvalid", "u_wr_data",
      "u_wr_dstrb", "u_wr_dlast", "m_awready", "m_wready", "m_bvalid")


@cocotb.test()
async def early_beats_across_holds(dut):
    await start_clock_and_reset(dut, low=IN)
    rng = random.Random(int(os.environ.get("ASP_SEED", "1")) * 7 + 3)
    bursts = []  # the unit's: [beats, request taken, beats given, address]
    req = None  # the burst whose request is shown
    hold = held = 0
    aws, beats_in, b_due = [], 0, []  # AXI side: AW lengths not yet given all beats
    holds = early_at_hold = 0
    shown = early = False  # a beat shown and not taken; its burst not taken yet
    for _ in range(20000):
        if not hold and rng.random() < (0.3 if early else 0.01):
            hold, held, bursts, req = 1, 0, [], None  # the unit's reset drops everything
            holds += 1
            early_at_hold += early
            shown = False
        if not hold:  # a burst planned (its beats may be shown already), then requested
            if all(x[1] for x in bursts) and len(bursts) < 4 and rng.random() < 0.3:
                bursts.append([rng.randint(1, 8), 0, 0, 0x1000 * rng.randint(0, 63)])
            if req is None and bursts and not bursts[-1][1] and rng.random() < 0.3:
                req = bursts[-1]
        front = next((b for b in bursts if b[2] < b[0]), None)
        # a beat for the front burst, its request taken or (early) still shown; once shown
        # it stays until taken (the unit's stream contract)
        if front is not None and not hold and (shown or front[1] or rng.random() < 0.3):
            beat, shown = front, True
        else:
            beat, shown = None, False
        early = shown and not front[1]
        c = {"hold": hold, "u_wr_valid": int(req is not None and not hold),
             "u_wr_addr": req[3] if req else 0, "u_wr_beats": req[0] if req else 1,
             "u_wr_dvalid": int(beat is not None and not hold),
             "u_wr_data": 0x5A + (beat[2] if beat else 0), "u_wr_dstrb": 0xF,
             "u_wr_dlast": int(beat is not None and beat[2] == beat[0] - 1),
             "m_awready": int(rng.random() < 0.5), "m_wready": int(rng.random() < 0.5),
             "m_bvalid": int(bool(b_due) and b_due[0] <= 0)}
        for k in IN:
            getattr(dut, k).value = c[k]
        await ReadOnly()
        if hold and int(dut.u_wr_dvalid.value) == 0 and front is not None and not front[1]:
            early_at_hold += 1
        req_fire = c["u_wr_valid"] and int(dut.u_wr_ready.value)
        beat_fire = c["u_wr_dvalid"] and int(dut.u_wr_dready.value)
        aw = int(dut.m_awvalid.value) and c["m_awready"]
        w = int(dut.m_wvalid.value) and c["m_wready"]
        wlast = int(dut.m_wlast.value)
        quiet = int(dut.quiet.value)
        if aw:
            aws.append(int(dut.m_awlen.value) + 1)
        if w:
            assert aws, "W beat with no AW"
            beats_in += 1
            assert bool(wlast) == (beats_in == aws[0]), "WLAST not on its burst's last beat"
            if wlast:
                aws.pop(0)
                beats_in = 0
                b_due.append(rng.randint(1, 20))
        if c["m_bvalid"]:
            b_due.pop(0)  # m_bready is always high
        await RisingEdge(dut.clk)
        b_due = [d - 1 for d in b_due]
        if req_fire:
            req[1], req = 1, None
        if beat_fire:
            shown = False
            beat[2] += 1
            if beat[2] == beat[0]:
                bursts.remove(beat)
        if hold:
            held += 1
            if quiet and held > 3 and rng.random() < 0.3:
                hold = 0
    dut._log.info(f"holds {holds}, beats shown before their burst at a hold {early_at_hold}")
    assert holds > 50 and early_at_hold > 10
