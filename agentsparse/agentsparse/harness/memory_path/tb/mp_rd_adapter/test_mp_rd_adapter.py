"""cocotb test of rtl/mp_rd_adapter.sv: AR bursts from model/adapter.py::ar_stream, per-tag
response order from model/adapter.py::per_tag_order (with rsp_last on the final beat of
each request and on no other), against the behavioural AXI memory with several IDs,
mid-burst interleaving, AR-ready stalls (so a request waits on a held AR) and random
response back-pressure; occupancy never exceeds MAX_OUTSTANDING and equals the memory's
own count. The stimulus runs in phases of 300 cycles, each with its own request rate and
response-ready rate: phases that offer a request every cycle reach the credit limit,
phases with a fast unit and gaps between requests let the response FIFO run empty while
bursts are in flight."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import adapter
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset
from agentsparse.hwtools.sim import AxiReadMemory


@cocotb.test()
async def adapter_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(5)
    bb, n_ids = P["BEAT_BYTES"], 1 << P["TAG_W"]
    mem_bytes = {a: rng.randbytes(bb) for a in range(0, 64 * 4096, bb)}
    reqs = []
    for _ in range(300):
        beats = rng.randint(1, P["MAX_BURST"])
        page = rng.randrange(64) * 4096
        off = rng.randrange(0, P["PAGE_BEATS"] - beats + 1) * bb
        reqs.append((rng.randrange(n_ids), page + off, beats))
    core = AxiReadMemory(mem_bytes, beat_bytes=bb, n_ids=n_ids, latency=40, jitter=20,
                         interleave_p=0.3, r_offer_p=0.9, ar_ready_p=0.6,
                         max_burst_beats=P["MAX_BURST"], seed=6)
    mem_int = {a: int.from_bytes(v, "little") for a, v in mem_bytes.items()}
    data = adapter.per_tag_order(reqs, mem_int, P)
    lasts: dict[int, list[bool]] = {}  # per tag: rsp_last of each beat, from the requests
    for t, _, b in reqs:
        lasts.setdefault(t, []).extend([False] * (b - 1) + [True])
    expect = {t: list(zip(data[t], lasts[t], strict=True)) for t in data}
    got = {t: [] for t in range(n_ids)}
    pending = list(reqs)
    occ_max = 0
    offered = False  # a request is on the port, not yet taken (held until it is)
    p_req = p_rsp = 1.0
    seen = {"limit": 0, "empty_in_flight": 0, "ar_stalled_with_request": 0}
    for name in ("req_valid", "rsp_ready", "m_arready", "m_rvalid", "m_rlast"):
        getattr(dut, name).value = 0
    for cyc in range(60000):
        if cyc % 300 == 0:  # a new phase
            p_req = rng.choice((1.0, 1.0, 0.5))
            p_rsp = rng.choice((0.3, 0.7, 1.0))
        out = core.begin_cycle()
        dut.m_arready.value = int(out["arready"])
        dut.m_rvalid.value = int(out["rvalid"])
        dut.m_rdata.value = out["rdata"]
        dut.m_rid.value = out["rid"]
        dut.m_rlast.value = int(out["rlast"])
        if not offered:
            offered = bool(pending) and rng.random() < p_req
        dut.req_valid.value = int(offered)
        if pending:
            t, a, b = pending[0]
            dut.req_tag.value, dut.req_addr.value, dut.req_beats.value = t, a, b
        dut.rsp_ready.value = int(rng.random() < p_rsp)
        await ReadOnly()
        occ = int(dut.occupancy.value)
        assert occ == core.occupancy, "occupancy differs from the memory's count"
        occ_max = max(occ_max, occ)
        seen["limit"] += occ == P["MAX_OUTSTANDING"]
        seen["empty_in_flight"] += core.occupancy > 0 and not int(dut.rsp_valid.value)
        seen["ar_stalled_with_request"] += (offered and int(dut.m_arvalid.value)
                                            and not int(dut.m_arready.value))
        if offered and int(dut.req_ready.value):
            pending.pop(0)
            offered = False
        if int(dut.rsp_valid.value) and int(dut.rsp_ready.value):
            got[int(dut.rsp_tag.value)].append((int(dut.rsp_data.value),
                                                bool(int(dut.rsp_last.value))))
        core.end_cycle(bool(int(dut.m_arvalid.value)), int(dut.m_arid.value),
                       int(dut.m_araddr.value), int(dut.m_arlen.value),
                       bool(int(dut.m_rready.value)))
        await RisingEdge(dut.clk)
        if not pending and core.occupancy == 0 and sum(map(len, got.values())) == \
                sum(map(len, expect.values())):
            break
    dut._log.info(f"stimulus: {seen}")
    assert core.ar_log == [(i, a, n + 1) for i, a, n in adapter.ar_stream(reqs)]
    for t in range(n_ids):  # the first differing beat, if any
        want = expect.get(t, [])
        bad = next((k for k, (g, w) in enumerate(zip(got[t], want, strict=False)) if g != w), None)
        assert bad is None and len(got[t]) == len(want), (
            f"tag {t}: beat {bad} (data, last) {got[t][bad] if bad is not None else None} "
            f"!= {want[bad] if bad is not None else None}; {len(got[t])} of {len(want)}")
    assert occ_max <= P["MAX_OUTSTANDING"]
    assert all(seen.values()), f"stimulus did not reach {seen}"
