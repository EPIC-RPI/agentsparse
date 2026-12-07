"""cocotb test of rtl/mp_unit_select.sv (default N_UNITS = 1 overridden to 3 by the
runner): for every select value, model/unit_select.py::select names the unit whose
outputs pass through and which alone sees the handshake inputs."""

import json
import os
import random

import cocotb
from cocotb.triggers import Timer

from agentsparse.harness.memory_path.model.unit_select import select
from agentsparse.harness.memory_path.tb.common import P

N = json.loads(os.environ.get("ASP_TB_MODULE_PARAMS", '{"N_UNITS": 3}'))["N_UNITS"]
SINGLE = ("req_valid", "rsp_ready", "out_valid", "out_last", "done")
WIDE = {"req_addr": P["ADDR_W"], "req_beats": P["BEATS_W"], "req_tag": P["TAG_W"],
        "out_data": P["OUT_W"], "tbl_addr": P["TBL_AW"]}
GATED = {"start": "u_start", "req_ready": "u_req_ready", "rsp_valid": "u_rsp_valid",
         "out_ready": "u_out_ready"}


@cocotb.test()
async def select_matches_golden(dut):
    rng = random.Random(15)
    for sel in range(1 << P["SEL_W"]):
        vals = {name: [rng.getrandbits(1) for _ in range(N)] for name in SINGLE}
        vals.update({name: [rng.getrandbits(w) for _ in range(N)] for name, w in WIDE.items()})
        for name, per_unit in vals.items():
            w = WIDE.get(name, 1)
            getattr(dut, f"u_{name}").value = sum(v << (w * k) for k, v in enumerate(per_unit))
        for name in GATED:
            getattr(dut, name).value = 1
        dut.sel.value = sel
        await Timer(1, unit="ns")
        k = select(sel, N)
        for name, per_unit in vals.items():
            assert int(getattr(dut, name).value) == per_unit[k], f"sel {sel}: {name}"
        for vec in GATED.values():
            assert int(getattr(dut, vec).value) == 1 << k, f"sel {sel}: {vec}"
