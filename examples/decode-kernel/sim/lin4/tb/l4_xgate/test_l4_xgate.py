"""cocotb test of hw/rtl/l4_xgate.sv (combinational, no clock) against
model/l4c.py::xgate: frames passed while pass is high and the stub word while stub is
high, with random valid and ready; nothing moves with both controls low."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, l4c  # noqa: E402

from agentsparse.flow.tb import report  # noqa: E402


@cocotb.test()
async def xgate_matches_golden(dut):
    rng = random.Random(81)
    ops = []
    for k in range(40):
        ops.append(None if k % 4 == 3 else
                   [rng.getrandbits(P["BEAT_W"]) for _ in range(rng.randint(1, 5))])
    want = l4c.xgate(ops)
    got, events = [], 0
    for fr in ops:
        k = 0
        n = 1 if fr is None else len(fr)
        while k < n:
            mode = rng.choice(("on", "on", "on", "off"))
            valid, ready = int(rng.random() < 0.7), int(rng.random() < 0.7)
            word = fr[k] if fr is not None else rng.getrandbits(P["BEAT_W"])
            last = int(fr is not None and k == n - 1)
            getattr(dut, "pass").value = int(mode == "on" and fr is not None)
            dut.stub.value = int(mode == "on" and fr is None)
            dut.x_valid.value, dut.x_data.value, dut.x_last.value = valid, word, last
            dut.xg_ready.value = ready
            await Timer(1, unit="ns")                 # no clock: let the logic settle
            xv, xr = int(dut.xg_valid.value), int(dut.x_ready.value)
            if mode == "off":                         # closed: nothing offered or taken
                assert (xv, xr, int(dut.w_take.value), int(dut.f_end.value)) == (0, 0, 0, 0)
                continue
            moved = xv and ready
            assert xr == int(fr is not None and ready)
            assert int(dut.w_take.value) == int(fr is not None and valid and ready)
            assert xv == (1 if fr is None else valid)
            if moved:
                item = (int(dut.xg_data.value), int(dut.xg_last.value))
                got.append(item)
                assert int(dut.f_end.value) == item[1]
                events += item[1]
                k += 1
            else:
                assert int(dut.f_end.value) == 0
    assert got == want and events == len(ops)
    report(vectors=len(want))
