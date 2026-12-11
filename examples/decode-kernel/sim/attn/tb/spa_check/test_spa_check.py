"""cocotb test of hw/rtl/spa_check.sv: reject and no_query against model/op_spa.py::frame_check
for every reason of the domain amendment (contract section 5, 2026-11-23), each on its own
and at its boundary (kf = KF_MIN and KF_MIN - 1, n_cand = N_CAND_MAX and one more, an image
one byte short of a region's end and exactly long enough), under DENSE and not, with the
seeded frames of the model tests and fields drawn at random over the whole descriptor."""

import struct

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from config import PARAMS

from op_spa import frame_check, frame_desc, random_image, random_queries
from spa_ref import frame as sf

BEAT = 32


def _row(d, q, cut=None, **patch):
    buf = bytearray(sf.pack_frame(d, q))
    for nm, val in patch.items():
        if nm.startswith("tier"):
            struct.pack_into("<BBH", buf, sf.TIER_OFFSET + 4 * int(nm[4:]), *val)
            continue
        code, off = next((c, o) for f, c, o in sf.DESC_FIELDS if f == nm)
        struct.pack_into("<" + code, buf, off, val)
    return bytes(buf[:cut] if cut else buf)


def _cases(rng):
    img = random_image(rng, 6, 20)
    n = len(img.data)
    d = frame_desc(img, 20, ((8, 8, 2), (4, 4, 2)), g=2)
    q = random_queries(rng, 2)
    yield _row(d, q), n
    yield _row(d, q), n - 1  # the tail's last page one byte past the image
    yield _row(d, q, n_tail=0), n - 1
    for kw in ({"g": 0}, {"g": 5}, {"g": 255}, {"n_tiers": 0}, {"n_tiers": 5},
               {"n_tiers": 255}, {"tier1": (0, 4, 2)}, {"tier1": (4, 1, 2)},
               {"tier0": (10, 8, 2)}, {"tier3": (0, 0, 0)}, {"n_tiers": 4, "tier3": (0, 0, 0)},
               {"kf": -3}, {"kf": -2}, {"kf": -128}, {"kf": 127}, {"cent_base": 4},
               {"sink_base": d.sink_base + 1}, {"tail_base": d.tail_base + 16},
               {"n_tail": 33}, {"n_cand": 40}, {"page_first": 5}, {"flags": 0},
               {"cent_base": 0xFFFFFFE0}, {"tail_base": 0xFFFFFFE0}):
        yield _row(d, q, **kw), n
    yield _row(d, q, cut=64 + 128), n  # one query's beats of two
    yield _row(d, q, cut=64), n
    yield _row(d, q) + bytes(256), n  # more beats than needed
    big = random_image(rng, PARAMS["N_CAND_MAX"] + 2, 0)
    db = frame_desc(big, 0, ((8, 8, 2),), g=1)
    qb = random_queries(rng, 1)
    yield _row(db, qb), len(big.data)
    yield _row(db, qb, n_cand=PARAMS["N_CAND_MAX"]), len(big.data)
    yield _row(db, qb, flags=sf.F_DENSE | sf.F_SINK | sf.F_LEVELS), len(big.data)
    for _ in range(300):  # every field at random
        raw = bytearray(rng.integers(0, 256, 64, dtype=np.uint8).tobytes())
        raw[0:24] = b"".join(struct.pack("<I", int(v) & ~(0 if rng.random() < 0.2 else 31))
                             for v in rng.integers(0, 1 << 20, 6))
        raw[33] = int(rng.integers(0, 6))  # g, mostly in range
        raw[35] = int(rng.integers(0, 6))
        for i in range(4):
            raw[36 + 4 * i] = int(rng.choice([2, 4, 6, 8, 2, 4, 0, 3, 9]))
            raw[37 + 4 * i] = int(rng.choice([2, 4, 6, 8, 2, 4, 0, 3, 9]))
        nb = int(rng.integers(2, 20))
        yield bytes(raw) + bytes((nb - 2) * BEAT), int(rng.integers(0, 1 << 24))


@cocotb.test()
async def verdicts_match_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    dut.rst_n.value = 0
    dut.desc.value, dut.beats.value, dut.img_bytes.value, dut.dense_call.value = 0, 0, 0, 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    rng = np.random.default_rng(41)
    k = 0
    for row, img_bytes in _cases(rng):
        for dense in (0, 1):
            dut.desc.value = int.from_bytes(row[:64].ljust(64, b"\0"), "little")
            dut.beats.value = -(-len(row) // BEAT)
            dut.img_bytes.value, dut.dense_call.value = img_bytes, dense
            await RisingEdge(dut.clk)  # the region ends registered
            await RisingEdge(dut.clk)
            why = frame_check(row, img_bytes, bool(dense))
            got = (int(dut.no_query.value), int(dut.reject.value))
            if why == "g=0":
                assert got[0] == 1, (k, why)
            else:
                assert got == (0, int(why is not None)), (k, dense, why, got)
            k += 1
    dut._log.info(f"{k} verdicts equal to frame_check")
