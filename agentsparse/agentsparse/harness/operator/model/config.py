"""Parameters of the operator harness: the only place they are defined.

The operator slot speaks the memory-path request/response interface on its resident port,
so its memory-side widths are the memory-path harness's (``memory_path.model.config``, at
``OUT_BEATS = 1``). This file adds the slot's own: the input and output stream widths
(one read beat each in this version), the per-call configuration widths, the counter set
and the built-in units' constants. ``rtl/gen/op_params.svh`` is generated from them
(``python -m agentsparse.harness.operator.model.config --emit DIR``) and committed beside
the memory-path header ``rtl/gen/mp_params.svh``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.model import config as mp_config

PARAMS: dict[str, Any] = {
    "CLK_MHZ": 300,  # kernel clock on the card
    "N_OPND": 4,  # operand-table entries: 0 = the stream operand, 1.. = resident operands
    # HBM pseudo-channels every master reaches (sp= in the link, one range for all three
    # ports so any card tensor can be any operand: the platform's HBM switch routes each
    # request to the channel that holds its address).
    "HBM_RANGE": (0, 7),
    # Default placement (runtime): the stream pool, the output pool, resident operands
    # round-robin; different channels on purpose (regions on one channel collide,
    # memory-path README "Several streams and banks").
    "IN_CHANNEL": 0,
    "OUT_CHANNEL": 2,
    "RES_CHANNELS": (4, 5, 6, 7),
}

# Memory-side parameters the slot fixes (the rest are the memory-path defaults).
MP_FIXED: dict[str, Any] = {"OUT_BEATS": 1}

FIXED: dict[str, int] = {
    "FRAMES_W": 32,  # cfg_frames bits
    "CALLS_W": 16,  # STATUS[31:16]: calls completed since reset (wraps)
    # STATUS[3:0]: busy, unit running, drain idle, feeder idle (OP_-prefixed: the
    # memory-path parameters have their own STATUS_W, which this must not overwrite)
    "OP_STATUS_W": 4,
    "DS_LANES": 32,  # op_dense_small: outputs per frame = int8 weights per beat
    "DS_ACC_W": 32,  # op_dense_small: accumulator bits per output
    "DS_PROD_W": 16,  # op_dense_small: an int8 x int8 product
    "DS_NB_W": 16,  # op_dense_small cfg_user[15:0]: input beats per frame
    "DS_BIAS_BIT": 16,  # op_dense_small cfg_user[16]: add the bias operand (entry 2)
    "DS_ELEM_W": 8,  # op_dense_small: bits of one activation or weight (int8)
    "EV_W": 6,  # counter events per port: req, rsp, req stall, rsp stall, stream, stall
    "FEED_EV_W": 4,  # the feeder port's own events: req, rsp, req stall, rsp stall
}

# The slot's write port (rtl/op_wr_adapter.sv): bursts requested and not yet acknowledged
# at most WR_MAX_PEND, counted on WR_PEND_W bits (wr_pending). In a header of their own,
# op_wr_params.svh, so op_params.svh stays byte for byte what every bitstream was built from.
WRITE: dict[str, int] = {"WR_MAX_PEND": 32, "WR_PEND_W": 6}

COUNTERS = (
    # resident port and output stream (mp_counters instance 0)
    "busy_cycles",  # cycles from start through the unit's done
    "res_requests",  # resident-port request handshakes
    "res_beats_requested",
    "res_beats_delivered",  # resident-port response handshakes
    "res_req_stall_cycles",
    "res_rsp_stall_cycles",
    "out_beats",  # output-stream handshakes
    "out_stall_cycles",  # out_valid && !out_ready (the drain holds the unit back)
    "res_occ_sum",  # per-cycle sum of resident reads outstanding at the memory
    "res_occ_max",
    # input feeder's read port and input stream (mp_counters instance 1)
    "in_busy_cycles",  # = busy_cycles (same run window; a consistency check)
    "in_requests",
    "in_beats_requested",
    "in_beats_delivered",
    "in_req_stall_cycles",
    "in_rsp_stall_cycles",
    "in_beats",  # input-stream handshakes (the unit took a beat)
    "in_stall_cycles",  # in_valid && !in_ready (the unit holds the feeder back)
    "in_occ_sum",
    "in_occ_max",
)
COUNTERS_PER_PORT = 10  # one mp_counters instance per port
# Counters read after the checksum (appended: every earlier offset unchanged; MAGIC "OPS2")
EXTRA_COUNTERS = (
    "res_active_cycles",  # resident port in use: a read outstanding, ARVALID or RVALID
)


def params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Effective parameters: the memory-path parameters (``OUT_BEATS = 1``, overrides
    that name memory-path parameters), the slot's own, the derived ones."""
    over = dict(overrides or {})
    own = {k: over.pop(k) for k in list(over) if k in PARAMS}
    for key in MP_FIXED:
        if key in over and over[key] != MP_FIXED[key]:
            raise ValueError(f"the operator slot needs {key}={MP_FIXED[key]}")
    p = mp_config.params({**over, **MP_FIXED})
    p.update(PARAMS)
    p.update(own)
    p.update(FIXED)
    p.update(WRITE)
    if (1 << p["WR_PEND_W"]) <= p["WR_MAX_PEND"]:
        raise ValueError("WR_PEND_W must count 0..WR_MAX_PEND")
    p["IN_W"] = p["BEAT_W"]  # one read beat per input word
    p["OUT_W"] = p["BEAT_W"]  # one read beat per output word
    p["IN_BYTES"] = p["IN_W"] // 8
    p["OP_N_COUNTERS"] = len(COUNTERS)
    p["DS_OUT_BEATS"] = p["DS_LANES"] * p["DS_ACC_W"] // p["OUT_W"]  # output beats/frame
    if not 2 <= p["N_OPND"] <= MAX_OPND:
        raise ValueError(f"N_OPND must be 2..{MAX_OPND} (the register map holds {MAX_OPND})")
    p["OPND_BYTES_W"] = 32  # cfg_opnd_bytes bits per entry
    p["N_STREAM"] = 1  # stream operands (v0: one; the seam for a second input stream)
    p["MAX_OPND"] = MAX_OPND
    return p


MAX_OPND = 4  # operand-table entries the register map has room for


def check_dense_small(p: dict[str, Any]) -> None:
    """Refuse parameters op_dense_small cannot be built with (called where it is built,
    not by :func:`params`: a kernel without the unit may use another beat width)."""
    if p["DS_LANES"] * 8 != p["BEAT_W"]:
        raise ValueError(f"op_dense_small takes one int8 weight per lane from each beat: "
                         f"DS_LANES * 8 = {p['DS_LANES'] * 8} != BEAT_W = {p['BEAT_W']} "
                         "(set DS_LANES = BEAT_W / 8, or leave op_dense_small out)")

HEADER_KEYS = ("IN_W", "IN_BYTES", "FRAMES_W", "CALLS_W", "OP_STATUS_W", "OP_N_COUNTERS",
               "N_OPND", "OPND_BYTES_W", "DS_LANES", "DS_ACC_W", "DS_PROD_W", "DS_NB_W",
               "DS_OUT_BEATS", "DS_BIAS_BIT", "DS_ELEM_W", "EV_W", "FEED_EV_W", "MAX_OPND")


def header_text(p: dict[str, Any]) -> str:
    lines = [
        "// GENERATED by agentsparse.harness.operator.model.config; never edit by hand.",
        "`ifndef OP_PARAMS_SVH",
        "`define OP_PARAMS_SVH",
    ]
    lines += [f"`define OP_{k.removeprefix('OP_')} {p[k]}" for k in HEADER_KEYS]
    lines += ["`endif", ""]
    return "\n".join(lines)


WR_HEADER_KEYS = ("WR_MAX_PEND", "WR_PEND_W")


def wr_header_text(p: dict[str, Any]) -> str:
    """``op_wr_params.svh``: the write port's widths (``OP_WR_PEND_W``: bits of
    ``wr_pending``; ``OP_WR_MAX_PEND``: bursts pending at most)."""
    lines = [
        "// GENERATED by agentsparse.harness.operator.model.config; never edit by hand.",
        "`ifndef OP_WR_PARAMS_SVH",
        "`define OP_WR_PARAMS_SVH",
    ]
    lines += [f"`define OP_{k} {p[k]}" for k in WR_HEADER_KEYS]
    lines += ["`endif", ""]
    return "\n".join(lines)


def emit(directory: str | Path, overrides: dict[str, Any] | None = None) -> list[Path]:
    """Write ``op_params.svh``, ``mp_params.svh`` and ``op_wr_params.svh`` (the write
    port's) for ``overrides`` into ``directory``."""
    p = params(overrides)
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "op_params.svh"
    path.write_text(header_text(p))
    mp = d / "mp_params.svh"
    mp.write_text(mp_config.header_text(p))
    wr = d / "op_wr_params.svh"
    wr.write_text(wr_header_text(p))
    return [path, mp, wr]


COMMITTED_DIR = Path(__file__).resolve().parents[1] / "rtl" / "gen"


def check_committed() -> bool:
    """The committed headers equal what the parameters generate."""
    p = params()
    return ((COMMITTED_DIR / "op_params.svh").read_text() == header_text(p)
            and (COMMITTED_DIR / "mp_params.svh").read_text() == mp_config.header_text(p)
            and (COMMITTED_DIR / "op_wr_params.svh").read_text() == wr_header_text(p))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--emit", metavar="DIR",
                    help="write op_params.svh, mp_params.svh, op_wr_params.svh")
    ap.add_argument("--check", action="store_true", help="committed headers are current")
    args = ap.parse_args(argv)
    if args.emit:
        for path in emit(args.emit):
            print(path)
    if args.check and not check_committed():
        print(f"{COMMITTED_DIR} headers are stale: regenerate with --emit", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
