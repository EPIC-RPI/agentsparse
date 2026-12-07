"""cocotb test of rtl/op_seq_bus.sv against model/seq.py::bus_transactions and bus_grant:
the call writer (ex) and the waiter (wt) offer random reads and writes with random gaps;
a cocotbext-axi AXI-Lite RAM with random pauses on every channel serves them. Every
request becomes exactly one transaction in the order taken (the writer first when both
ask), a read returns the RAM word as the earlier transactions left it, and each response
reaches its own client. The AXI-Lite port under the protocol monitor."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import count_cycles, pauses, ram, reset, rng, source


@cocotb.test()
async def transactions_in_order(dut):
    r = rng(11)
    for name in ("ex", "wt"):
        getattr(dut, f"{name}_valid").value = 0
    mem = ram(dut, "m")
    pauses(mem, r, 0.4)
    await reset(dut)
    mon = attach(dut, axi=["m"])
    clock = [0]
    cocotb.start_soon(count_cycles(dut, clock))
    reqs = {c: [{"write": int(r.random() < 0.5), "addr": 4 * r.randrange(64),
                 "wdata": r.getrandbits(32)} for _ in range(60)] for c in ("ex", "wt")}
    taken: dict[str, list] = {"ex": [], "wt": []}
    order = []  # the requests in the order the bus took them, from its ports
    rsps: dict[int, list] = {0: [], 1: []}
    both = []  # cycles in which both clients offered while the bus was idle

    async def responses():
        while True:
            await FallingEdge(dut.clk)
            await ReadOnly()
            for n in ("ex", "wt"):
                if int(getattr(dut, f"{n}_valid").value) and int(getattr(dut, f"{n}_ready").value):
                    order.append((n, int(getattr(dut, f"{n}_write").value),
                                  int(getattr(dut, f"{n}_addr").value),
                                  int(getattr(dut, f"{n}_wdata").value)))
            if int(dut.rsp_valid.value):
                rsps[int(dut.rsp_owner.value)].append((int(dut.rsp_rdata.value),
                                                       int(dut.rsp_err.value)))
            if int(dut.ex_valid.value) and int(dut.wt_valid.value) and int(dut.ex_ready.value):
                both.append(int(dut.wt_ready.value))

    cocotb.start_soon(responses())
    a = cocotb.start_soon(source(dut, "ex", reqs["ex"], r, 0.3, taken["ex"], clock))
    b = cocotb.start_soon(source(dut, "wt", reqs["wt"], r, 0.3, taken["wt"], clock))
    await a
    await b
    for _ in range(40):
        await RisingEdge(dut.clk)
    assert sorted((n, w, a, d) for n, w, a, d in order) == sorted(
        (n, it["write"], it["addr"], it["wdata"]) for n in ("ex", "wt") for _, it in taken[n])
    golden = S.bus_transactions(order)
    shadow: dict[int, int] = {}
    want: dict[int, list] = {0: [], 1: []}
    for client, write, addr, data in golden:
        if write:
            shadow[addr] = data
            want[client == "wt"].append((0, 0))
        else:
            want[client == "wt"].append((shadow.get(addr, 0), 0))
    assert rsps == want
    assert all(S.bus_grant(True, True) == "ex" and not wt for wt in both), both
    for addr, v in shadow.items():
        assert int.from_bytes(mem.read(addr, 4), "little") == v
    mon.check()
