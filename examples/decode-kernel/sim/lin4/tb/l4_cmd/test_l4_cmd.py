"""cocotb test of hw/rtl/l4_cmd.sv against model/l4c.py::decode: a token's lin4 commands in
the kernel's order and the refusals after them (void, a stub vector, a refused arg1, a RUN
with no LOADX, an opcode lin4 does not have, END), with the activation frames on offer all
the time (the decoder lets exactly one through a LOADX), random gaps on every input and
random stalls on every output; the words passed to the groups, each RUN's descriptor with
the configuration at its handshake, and every token."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Source, l4c, session, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"c_valid": 0, "c_data": 0, "t_ready": 0, "x_valid": 0, "x_data": 0, "x_last": 0,
        "xg_ready": 0, "r_ready": 0, "d_valid": 0, "d_status": 0, "d_rows": 0}
OUTS = ("c_ready", "t_valid", "t_data", "x_ready", "xg_valid", "xg_data", "xg_last",
        "r_valid", "r_void", "r_code", "cfg_layer", "cfg_rows", "cfg_rows_en", "d_ready")


@cocotb.test()
async def decoder_matches_golden(dut):
    rng = random.Random(61)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cmds, xs, ws = session(P["NP"])
    g = l4c.decode(cmds, xs, ws)
    cs = Source(cmds, rng, 0.7)
    xsrc = Source([(w, int(i == len(f) - 1)) for f in xs for i, w in enumerate(f)], rng, 0.8)
    ds = Source(g["done"], rng, 0.7)
    got_xg, got_r, got_t = [], [], []
    for _ in range(100 * (len(g["xg"]) + len(cmds)) + 500):
        on_c, on_x, on_d = cs.offer(), xsrc.offer(), ds.offer()
        xw, xl = xsrc.item() if on_x else (0, 0)
        st, rows = ds.item() if on_d else (0, 0)
        xr, rr, tr = stall(rng, 0.3), stall(rng, 0.3), stall(rng, 0.3)
        o = await bench.peek_many({"c_valid": int(on_c), "c_data": cs.item() if on_c else 0,
                                   "x_valid": int(on_x), "x_data": xw, "x_last": xl,
                                   "d_valid": int(on_d), "d_status": st, "d_rows": rows,
                                   "xg_ready": xr, "r_ready": rr, "t_ready": tr}, OUTS)
        if on_c and o["c_ready"]:
            cs.took()
        if on_x and o["x_ready"]:
            xsrc.took()
        if on_d and o["d_ready"]:
            ds.took()
        if o["xg_valid"] and xr:
            got_xg.append((o["xg_data"], o["xg_last"]))
        if o["r_valid"] and rr:
            assert o["cfg_rows_en"] == 1
            got_r.append((o["r_void"], o["r_code"], o["cfg_layer"], o["cfg_rows"]))
        if o["t_valid"] and tr:
            got_t.append(o["t_data"])
        if len(got_t) == len(g["tokens"]):
            break
    assert got_xg == g["xg"], (len(got_xg), len(g["xg"]))
    assert got_r == g["desc"], (got_r, g["desc"])
    assert got_t == g["tokens"], [(hex(a), hex(b)) for a, b in zip(got_t, g["tokens"])
                                  if a != b][:3]
    report(vectors=len(cmds))
