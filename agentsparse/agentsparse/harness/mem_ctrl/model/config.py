"""Parameters of the mem-ctrl harness (a model memory controller): the only place they
are defined.

``rtl/gen/mc_params.svh`` is generated from :data:`PARAMS` and the selected timing set
(``python -m agentsparse.harness.mem_ctrl.model.config --emit DIR``) and committed; a run
with overrides writes its own header into its build directory. Every module, golden model
and testbench takes its widths, timings and field positions from here (through
:func:`params`), never from a literal.

The user side is the memory-path request/response interface, so its widths (``ADDR_W``,
``BEATS_W``, ``TAG_W``, ``CFG_W``) are the memory-path harness's own, computed by its
``model/config.py`` for the same ``BEAT_W`` / ``MAX_BURST`` / ``TAG_W``. One beat is one
DRAM transaction: ``BEAT_W`` follows the timing set (``tx_bytes * 8``: 256 for HBM, 512
for DDR5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.model import config as mp_config

from . import timing

PARAMS: dict[str, Any] = {
    "TIMING": "hbm2_u280",  # timing set (timing/<name>.toml); fixes BEAT_W and the geometry
    "ADDR_MAP": "u280",  # "u280" (row | BG1 | bank | column | BG0) or "rbc" (row | bank | column)
    "SCHED": "frfcfs",  # "frfcfs" (row hits first, then oldest) or "fcfs" (oldest only)
    "QUEUE_DEPTH": 32,  # requests the scheduler sees: its window (power of two)
    "RETURN_DEPTH": 0,  # return-buffer beats (power of two >= QUEUE_DEPTH; 0: = QUEUE_DEPTH)
    "REFRESH": 1,  # 1: all-bank refresh every REFI; 0: none (a test knob, not a device)
    "MAX_BURST": 16,  # most beats in one user request (memory-path: 16 or 64)
    "TAG_W": 2,  # user stream tag bits (memory-path: 1..4)
    "RD_SLOT": "mc_rd_pass",  # module in the read-data slot (baseline: mc_rd_pass)
    "REQ_SLOT": "mc_req_pass",  # module in the request slot (baseline: mc_req_pass)
    "UNIT": "mp_passthrough",  # memory-path unit in front of the controller (sim top)
    "PORT_LIMIT": 0,  # sim top only: requests outstanding at the port at most (0: no limit)
    "PORT_DELAY": 0,  # sim top only: cycles added to every response beat (a platform path)
}

FIXED: dict[str, int] = {
    "RET_FIFO_DEPTH": 4,  # return-path output FIFO entries (holds the RAM read pipeline)
    "CNT_W": 32,  # bits per counter
    "TS_W": 16,  # sim top: time-stamp bits of the port delay line
    "ROW_CMD_W": 2,  # row command code bits
    "ROW_ACT": 0,  # row command codes on the row bus
    "ROW_PRE": 1,
    "ROW_PREA": 2,
    "ROW_REF": 3,
    "FAW_ACTS": 4,  # activates allowed in one FAW window (JEDEC)
    "EV_N": 9,  # command events mc_cmd reports, one bit each (positions below)
    "EV_ACT": 0,  # ACT issued
    "EV_PRE": 1,  # PRE issued (one bank)
    "EV_PREA": 2,  # PREA issued (refresh)
    "EV_REF": 3,  # REF issued
    "EV_RD": 4,  # RD issued
    "EV_ROW": 5,  # a row command picked by the scheduler issued (ACT or PRE)
    "EV_BUSY": 6,  # refresh blocks the scheduler this cycle
    "EV_DROP": 7,  # a pick found illegal at issue (never, by construction)
    "EV_YIELD": 8,  # a legal row pick not issued (RD to the same bank, one bus, refresh)
    "LANE_W": 16,  # mc_rd_mask: element bits (one fp16/bf16 element)
    "MASK_K_W": 5,  # mc_rd_mask: slot_cfg bits holding K, the low bits cleared (0..16)
}

ADDR_MAPS = ("u280", "rbc")
SCHEDULERS = ("frfcfs", "fcfs")
COUNTERS = (
    "row_hits",  # requests whose first command was RD (row already open)
    "row_misses",  # requests whose first command was ACT (bank closed)
    "row_conflicts",  # requests whose first command was PRE (another row open)
    "cmd_act",  # commands by type
    "cmd_pre",
    "cmd_prea",
    "cmd_ref",
    "cmd_rd",
    "occ_sum",  # per-cycle sum of requests held (queue occupancy)
    "occ_max",  # most requests held
    "ref_busy_cycles",  # cycles the refresh manager blocked the scheduler
    "req_stall_cycles",  # req_valid && !req_ready at the user port
    "rsp_stall_cycles",  # rsp_valid && !rsp_ready at the user port
    "rsp_beats",  # response beats delivered
    "sched_drops",  # picks the issue stage found illegal (the prediction is exact: always 0)
    "row_yields",  # legal row picks not issued (bank used by the RD, one bus, refresh)
)


def clog2(n: int) -> int:
    return max(1, (n - 1).bit_length())


def log2_exact(n: int, what: str) -> int:
    if n < 1 or n & (n - 1):
        raise ValueError(f"{what}={n} must be a power of two")
    return n.bit_length() - 1


def field_lsbs(addr_map: str, bb: int, g: dict[str, int]) -> dict[str, int]:
    """Bit positions of the address fields. The bank group is split into its low bit
    (``BG_LO``) and the rest (``BG_HI``) so the U280 map, which interleaves bank groups at
    transaction granularity, and a plain row | bank | column map are one decoder.

    ``u280`` = row | BG_HI | bank | column | BG_LO | byte (HBMxci ``USER_MC0_ADDR_BIT``,
    profile section 3: addr[5] BG0, [10:6] column, [12:11] bank, [13] BG1, [27:14] row);
    ``rbc`` = row | bank | BG_HI | BG_LO | column | byte."""
    col_w, ba_w, bg_w = (log2_exact(g["columns"], "columns"),
                         log2_exact(g["banks_per_group"], "banks_per_group"),
                         log2_exact(g["bankgroups"], "bankgroups"))
    if addr_map == "u280":
        lo = bb
        col = lo + 1
        ba = col + col_w
        hi = ba + ba_w
        row = hi + bg_w - 1
    elif addr_map == "rbc":
        col = bb
        lo = col + col_w
        hi = lo + 1
        ba = hi + bg_w - 1
        row = ba + ba_w
    else:
        raise ValueError(f"ADDR_MAP={addr_map!r}: one of {ADDR_MAPS}")
    return {"COL_LSB": col, "BG_LO_LSB": lo, "BG_HI_LSB": hi, "BA_LSB": ba, "ROW_LSB": row}


def params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Effective parameters (``PARAMS`` then ``overrides``) plus the derived ones, checked:
    the memory-path user widths, the timing set's geometry and clocks, the field
    positions of the address map."""
    p = dict(PARAMS)
    unknown = sorted(set(overrides or {}) - set(PARAMS))
    if unknown:
        raise ValueError(f"unknown mem-ctrl parameters: {unknown}")
    p.update(overrides or {})
    if p["SCHED"] not in SCHEDULERS:
        raise ValueError(f"SCHED={p['SCHED']!r}: one of {SCHEDULERS}")
    qd = int(p["QUEUE_DEPTH"])
    if qd < 4 or qd > 256 or qd & (qd - 1):
        raise ValueError("QUEUE_DEPTH must be a power of two in 4..256")
    ts = timing.load(str(p["TIMING"]))
    g = ts.geometry
    mp = mp_config.params({"BEAT_W": g["tx_bytes"] * 8, "MAX_BURST": p["MAX_BURST"],
                           "TAG_W": p["TAG_W"]})
    for key in ("BEAT_W", "BEAT_BYTES", "BEATS_W", "ADDR_W", "CFG_W", "PAGE_BYTES"):
        p[key] = mp[key]
    p["BB_BITS"] = log2_exact(g["tx_bytes"], "tx_bytes")
    p["NBG"], p["NBA"] = g["bankgroups"], g["banks_per_group"]
    p["NB"] = p["NBG"] * p["NBA"]
    p["BG_W"] = log2_exact(p["NBG"], "bankgroups")
    p["BA_W"] = log2_exact(p["NBA"], "banks_per_group")
    p["BANK_W"] = p["BG_W"] + p["BA_W"]
    p["ROW_W"] = log2_exact(g["rows"], "rows")
    p["COL_W"] = log2_exact(g["columns"], "columns")
    p.update(field_lsbs(str(p["ADDR_MAP"]), p["BB_BITS"], g))
    p["DEV_AW"] = p["ROW_LSB"] + p["ROW_W"]  # byte-address bits of one channel
    p["TX_AW"] = p["DEV_AW"] - p["BB_BITS"]  # transaction-address bits
    p["QA_W"] = log2_exact(qd, "QUEUE_DEPTH")
    rd = int(p["RETURN_DEPTH"]) or qd
    if rd < qd or rd > 1024 or rd & (rd - 1):
        raise ValueError("RETURN_DEPTH must be 0 or a power of two in QUEUE_DEPTH..1024")
    p["RET_DEPTH"] = rd  # the return buffer's beats, resolved
    p["RA_W"] = log2_exact(rd, "RETURN_DEPTH")
    p["PORT_FIFO_DEPTH"] = 256 if int(p["PORT_DELAY"]) else 2  # sim top: delay line beats
    if int(p["PORT_DELAY"]) > 1000 or int(p["PORT_LIMIT"]) < 0:
        raise ValueError("PORT_DELAY at most 1000 cycles, PORT_LIMIT >= 0")
    p["FRFCFS"] = int(p["SCHED"] == "frfcfs")
    p["DUAL_CMD"] = int(ts.dual_cmd)
    p["REFRESH_EN"] = int(bool(p["REFRESH"]))
    for k, v in ts.ck.items():
        p[f"T_{k}"] = v
    p["REFI_W"] = clog2(ts.ck["REFI"] + 1)
    p["TCK_PS"] = ts.tck_ps
    p["N_CNT"] = len(COUNTERS)
    p.update(FIXED)
    if p["PAGE_BYTES"] % g["tx_bytes"]:
        raise ValueError("the user page must hold whole transactions")
    return p


HEADER_KEYS = (
    "BEAT_W", "BEAT_BYTES", "PAGE_BYTES", "MAX_BURST", "BEATS_W", "TAG_W", "ADDR_W", "CFG_W",
    "BB_BITS", "NBG", "NBA", "NB", "BG_W", "BA_W", "BANK_W", "ROW_W", "COL_W",
    "COL_LSB", "BG_LO_LSB", "BG_HI_LSB", "BA_LSB", "ROW_LSB", "DEV_AW", "TX_AW",
    "QUEUE_DEPTH", "QA_W", "RET_DEPTH", "RA_W", "FRFCFS", "DUAL_CMD", "REFRESH_EN",
    *(f"T_{k}" for k in timing.NAMES), "REFI_W", "N_CNT", *FIXED,
    "PORT_LIMIT", "PORT_DELAY", "PORT_FIFO_DEPTH",
    "RD_SLOT", "REQ_SLOT", "UNIT",
)


def header_text(p: dict[str, Any]) -> str:
    lines = [
        "// GENERATED by agentsparse.harness.mem_ctrl.model.config; never edit by hand.",
        f"// Timing set {p['TIMING']}, address map {p['ADDR_MAP']}, scheduler {p['SCHED']}.",
        "`ifndef MC_PARAMS_SVH",
        "`define MC_PARAMS_SVH",
    ]
    lines += [f"`define MC_{k} {p[k]}" for k in HEADER_KEYS]
    lines += ["`endif", ""]
    return "\n".join(lines)


def emit(directory: str | Path, overrides: dict[str, Any] | None = None) -> Path:
    """Write ``mc_params.svh`` (and the memory-path ``mp_params.svh`` of the same user
    widths, for the unit in front) into ``directory``; returns the mc header's path."""
    p = params(overrides)
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d / "mc_params.svh").write_text(header_text(p))
    mp_config.emit(d, {"BEAT_W": p["BEAT_W"], "MAX_BURST": p["MAX_BURST"],
                       "TAG_W": p["TAG_W"]})
    return d / "mc_params.svh"


COMMITTED_HEADER = Path(__file__).resolve().parents[1] / "rtl" / "gen" / "mc_params.svh"


def check_committed() -> bool:
    """The committed header equals what PARAMS generates (the parameter mirror)."""
    return COMMITTED_HEADER.read_text() == header_text(params())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--emit", metavar="DIR", help="write mc_params.svh into DIR")
    ap.add_argument("--check", action="store_true", help="committed header is current")
    args = ap.parse_args(argv)
    if args.emit:
        print(emit(args.emit))
    if args.check and not check_committed():
        print(f"{COMMITTED_HEADER} is stale: regenerate with --emit", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
