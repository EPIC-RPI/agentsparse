"""cocotb test of rtl/mc_sched.sv (stage P) against model/sched.py::schedule: random queue
contents on a few banks and rows, random next-cycle legality and guards; the registered
picks in cycle t+1 equal the golden picks for cycle t's inputs and the RD pick issuing in
cycle t. Both policies through ASP_TB_PARAMS."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.sched import schedule
from agentsparse.harness.mem_ctrl.tb.common import P, after_mask, check, drive, reset

W = {"e_bank": P["BANK_W"], "e_row": P["ROW_W"], "e_col": P["COL_W"], "e_slot": P["RA_W"]}
FIELDS = {"col_v": ("col_idx", "col_bank", "col_col", "col_slot"),
          "row_v": ("row_idx", "row_bank", "row_row")}


def case(rng):
    d, nb, nbg = P["QUEUE_DEPTH"], P["NB"], P["NBG"]
    rows = [rng.getrandbits(P["ROW_W"]) for _ in range(3)]
    banks = [rng.randrange(nb) for _ in range(4)]
    return dict(
        wait_vec=rng.getrandbits(d) & rng.getrandbits(d), hit_vec=rng.getrandbits(d),
        e_bank=[rng.choice(banks) for _ in range(d)], e_row=[rng.choice(rows) for _ in range(d)],
        e_col=[rng.getrandbits(P["COL_W"]) for _ in range(d)],
        e_slot=[rng.getrandbits(P["RA_W"]) for _ in range(d)], head=rng.randrange(d),
        bank_open_n=rng.getrandbits(nb), bank_act_ok_n=rng.getrandbits(nb),
        bank_rd_ok_n=rng.getrandbits(nb) | rng.getrandbits(nb), bank_pre_ok_n=rng.getrandbits(nb),
        act_ok_bg_n=rng.getrandbits(nbg), rd_ok_bg_n=rng.getrandbits(nbg) | rng.getrandbits(nbg),
        hit_waiting=rng.getrandbits(nb), old_valid=rng.getrandbits(1), old_idx=rng.randrange(d),
        old_bank=rng.choice(banks), old_conflict=rng.getrandbits(1),
        block=int(rng.random() < 0.05))


def with_after(x):
    return dict(x, after=after_mask(x["head"], P["QUEUE_DEPTH"]))


@cocotb.test()
async def sched_matches_golden(dut):
    rng = random.Random(9)
    await reset(dut, {"wait_vec": 0, "block": 1})
    want = {"col_v": 0, "row_v": 0}
    for cyc in range(400):
        x = with_after(case(rng))
        drive(dut, x, W)
        await ReadOnly()
        check(dut, want, cyc)
        got_v, got_i = int(dut.col_v.value), int(dut.col_idx.value)
        want = schedule(dict(x, issuing_v=got_v, issuing_idx=got_i), P)
        for valid, fields in FIELDS.items():
            if not want[valid]:
                for f in fields:
                    want[f] = None
        await RisingEdge(dut.clk)
