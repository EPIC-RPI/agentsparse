"""cocotb test of rtl/mc_cmd.sv against model/cmd.py::arbitrate (random picks, legality
and refresh requests; the bus count follows the timing set)."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.cmd import arbitrate
from agentsparse.harness.mem_ctrl.tb.common import P, combinational


@cocotb.test()
async def cmd_matches_golden(dut):
    rng = random.Random(7)
    nb, nbg = P["NB"], P["NBG"]
    cases = []
    for _ in range(400):
        ref = int(rng.random() < 0.1)
        cases.append(dict(
            c_v=rng.getrandbits(1), c_bank=rng.randrange(nb), c_col=rng.getrandbits(P["COL_W"]),
            r_v=rng.getrandbits(1), r_bank=rng.randrange(nb), bank_open=rng.getrandbits(nb),
            r_row=rng.getrandbits(P["ROW_W"]), bank_act_ok=rng.getrandbits(nb),
            bank_rd_ok=rng.getrandbits(nb), bank_pre_ok=rng.getrandbits(nb),
            act_ok_bg=rng.getrandbits(nbg), rd_ok_bg=rng.getrandbits(nbg), ref_valid=ref,
            ref_is_ref=rng.getrandbits(1), busy=int(ref or rng.random() < 0.1)))
    await combinational(dut, cases, lambda x: arbitrate(x, P))
