"""cocotb test of hw/rtl/l4_hcheck.sv against model/l4.py::hcheck: runs on every port
of the toy-D and l1b stripes, headers correct and with each field wrong."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4  # noqa: E402

import dk_vendor as V  # noqa: E402
from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"run_start": 0, "hdr_take": 0, "hdr_word": 0, "cfg_port": 0, "cfg_nports": 0,
        "cfg_layer": 0, "site": 0, "n64": 0}


@cocotb.test()
async def hcheck_matches_golden(dut):
    rng = random.Random(7)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    n = errs = 0
    for run in range(24):
        nports = [3, 24, 2][run % 3]
        port = rng.randrange(nports)
        site = rng.randrange(5)
        layer, n64 = rng.randrange(256), rng.choice([1, 2, 8, 16, 32, 128])
        base = {"cfg_port": port, "cfg_nports": nports, "site": site, "cfg_layer": layer,
                "n64": n64}
        await bench.peek_many({**IDLE, **base, "run_start": 1}, ("hdr_err",))
        for i in range(12):
            row = port + i * nports
            matrix = site
            fault = rng.choice([None, None, None, None, "magic", "matrix", "head", "row",
                                "layer", "din"])
            if fault == "matrix":
                matrix = (site + 1) % 5
            if fault == "row":
                row += 1
            hl = (layer + 1) % 256 if fault == "layer" else layer
            din = 64 * n64 + (rng.choice([64, -64, 1, 32]) if fault == "din" else 0)
            word = int.from_bytes(V.header(row, rng.randrange(256), matrix, hl, d_in=din,
                                           head=(matrix == 4) != (fault == "head")), "little")
            if fault == "magic":
                word ^= 1 << (80 + rng.randrange(16))
            junk = {"cfg_port": rng.getrandbits(8), "cfg_nports": rng.getrandbits(8),
                    "cfg_layer": rng.getrandbits(8)}   # read only at run_start
            got = await bench.peek_many({**base, **junk, "hdr_word": word, "hdr_take": 1,
                                         "run_start": 0}, ("hdr_err",))
            want = l4.hcheck(word, site, l4.expected_row(port, nports, i), layer, 64 * n64)
            assert got["hdr_err"] == int(want), (run, i, fault)
            assert want == (fault is not None)
            n += 1
            errs += int(want)
            await bench.peek_many({**base, "hdr_take": 0}, ("hdr_err",))  # a gap
    report(vectors=n, header_errors=(errs, "headers"))
