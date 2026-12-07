"""Parameters of the memory-path harness: the only place they are defined.

``rtl/gen/mp_params.svh`` is generated from :data:`PARAMS` (``python -m
agentsparse.harness.memory_path.model.config --emit DIR``) and committed; a run with
overrides writes its own header into its build directory and never touches the committed
one. Every module, golden model, testbench, host and build script takes its widths from
here (through :func:`params`), never from a literal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PARAMS: dict[str, Any] = {
    "BEAT_W": 256,  # bits per read beat; 256 = one HBM pseudo-channel beat (512 supported)
    "OUT_BEATS": 1,  # read beats per output beat: the consumer is OUT_BEATS * BEAT_W wide
    "MAX_BURST": 16,  # most beats in one request (16: the AXI3 limit at the HBM port)
    "TAG_W": 2,  # stream tag bits = AXI ID bits (1..4)
    "ADDR_W": 64,  # byte address bits
    "LEN_W": 32,  # cfg_len bits
    "CFG_W": 32,  # cfg_user bits
    "TBL_AW": 12,  # side-table address bits (4096 words)
    "TBL_DW": 32,  # side-table word bits (one host register write per word)
    "MAX_OUTSTANDING": 32,  # read requests the adapter keeps in flight at most
    "RSP_FIFO_DEPTH": 16,  # read-data beats buffered between AXI R and the unit
    "DRAIN_FIFO_DEPTH": 64,  # output beats buffered in front of the drain writer
    "PAGE_BYTES": 4096,  # no request may cross a multiple of this (AXI rule)
    "CLK_MHZ": 300,  # kernel clock on the card
}

# Fixed widths of the interfaces the harness speaks (AXI, its register map, its counters).
# Not tunable: they are emitted into the header so no module writes them as literals.
FIXED: dict[str, int] = {
    "AXIL_ADDR_W": 12,  # AXI-Lite address bits: the 4 KiB register window
    "AXIL_DATA_W": 32,  # AXI-Lite data bits = one register
    "AXIL_STRB_W": 4,  # AXI-Lite byte strobes
    "AXI_LEN_W": 8,  # AXI4 burst length field
    "AXI_SIZE_W": 3,  # AXI4 burst size field
    "AXI_BURST_W": 2,  # AXI4 burst type field
    "AXI_RESP_W": 2,  # AXI response field
    "CNT_W": 64,  # bits per counter
    "CSUM_W": 64,  # checksum bits ({s2, s1})
    "FOLD_W": 32,  # checksum fold and running-sum bits
    "PATTERN_W": 32,  # throttled-mode ready pattern bits
    "SEL_W": 4,  # unit-select bits: indices 0..15; a kernel holds 1..15 units (GEOMETRY [23:20])
    "STATUS_W": 3,  # STATUS register bits in use
    "LOG2B_W": 4,  # index-gather cfg_user field: log2 of the block size
    "ZIP_MAX_STREAMS": 4,  # mp_zip2: most streams (one tag each)
    "ZIP_FIFO_DEPTH": 128,  # mp_zip2: gather FIFO entries per stream (beats)
    "ZIP_LOG2S_W": 2,  # mp_zip2 cfg_user[1:0]: log2 of the stream count
    "ZIP_CREDIT_LSB": 8,  # mp_zip2 cfg_user[15:8]: beats in flight per stream (0 = FIFO)
    "ZIP_CREDIT_W": 8,
    "ZIP_STRIDE_LSB": 16,  # mp_zip2 cfg_user[31:16]: pages between two streams' regions
    "ZIP_STRIDE_W": 16,
}

ALLOWED = {"BEAT_W": (256, 512), "MAX_BURST": (16, 64), "TAG_W": (1, 2, 3, 4),
           "OUT_BEATS": (1, 2, 4)}
COUNTERS = (
    "busy_cycles",  # cycles from start through the unit's done pulse
    "requests",  # req handshakes
    "beats_requested",  # sum of req_beats over req handshakes
    "beats_delivered",  # rsp handshakes
    "req_stall_cycles",  # req_valid && !req_ready
    "rsp_stall_cycles",  # rsp_valid && !rsp_ready
    "out_beats",  # out handshakes
    "out_stall_cycles",  # out_valid && !out_ready
    "occ_sum",  # per-cycle sum of read requests outstanding at the memory
    "occ_max",  # most read requests outstanding at the memory
)
CONSUMER_MODES = {"sink": 0, "drain": 1, "throttled": 2}


def clog2(n: int) -> int:
    return max(1, (n - 1).bit_length())


def params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Effective parameters (``PARAMS`` then ``overrides``) plus the derived ones, checked."""
    p = dict(PARAMS)
    unknown = sorted(set(overrides or {}) - set(PARAMS))
    if unknown:
        raise ValueError(f"unknown harness parameters: {unknown}")
    p.update(overrides or {})
    for key, allowed in ALLOWED.items():
        if p[key] not in allowed:
            raise ValueError(f"{key}={p[key]} not supported; one of {allowed}")
    for key in ("RSP_FIFO_DEPTH", "DRAIN_FIFO_DEPTH"):
        if p[key] < 2 or p[key] & (p[key] - 1):
            raise ValueError(f"{key} must be a power of two >= 2")
    if p["DRAIN_FIFO_DEPTH"] < p["MAX_BURST"]:
        raise ValueError("DRAIN_FIFO_DEPTH must hold one maximum-length burst")
    p["BEAT_BYTES"] = p["BEAT_W"] // 8
    p["OUT_W"] = p["BEAT_W"] * p["OUT_BEATS"]  # the unit's out_data width (harness.md)
    p["OUT_BYTES"] = p["OUT_W"] // 8
    p["BEATS_W"] = (p["MAX_BURST"]).bit_length()  # holds 1..MAX_BURST
    p["PAGE_BEATS"] = p["PAGE_BYTES"] // p["BEAT_BYTES"]
    if p["MAX_BURST"] > p["PAGE_BEATS"]:
        raise ValueError("a maximum-length burst must fit in one page")
    p["OCC_W"] = clog2(p["MAX_OUTSTANDING"] + 1)
    p["N_COUNTERS"] = len(COUNTERS)
    p.update(FIXED)
    return p


HEADER_KEYS = (
    "BEAT_W", "BEAT_BYTES", "OUT_BEATS", "OUT_W", "OUT_BYTES", "MAX_BURST", "BEATS_W",
    "TAG_W", "ADDR_W", "LEN_W", "CFG_W",
    "TBL_AW", "TBL_DW", "MAX_OUTSTANDING", "OCC_W", "RSP_FIFO_DEPTH", "DRAIN_FIFO_DEPTH",
    "PAGE_BYTES", "PAGE_BEATS", "N_COUNTERS", *FIXED,
)


def header_text(p: dict[str, Any]) -> str:
    lines = [
        "// GENERATED by agentsparse.harness.memory_path.model.config; never edit by hand.",
        "`ifndef MP_PARAMS_SVH",
        "`define MP_PARAMS_SVH",
    ]
    lines += [f"`define MP_{k} {p[k]}" for k in HEADER_KEYS]
    lines += ["`endif", ""]
    return "\n".join(lines)


def emit(directory: str | Path, overrides: dict[str, Any] | None = None) -> Path:
    """Write ``mp_params.svh`` for ``overrides`` into ``directory``; returns its path."""
    path = Path(directory) / "mp_params.svh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header_text(params(overrides)))
    return path


COMMITTED_HEADER = Path(__file__).resolve().parents[1] / "rtl" / "gen" / "mp_params.svh"


def check_committed() -> bool:
    """The committed header equals what PARAMS generates (the parameter mirror)."""
    return COMMITTED_HEADER.read_text() == header_text(params())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--emit", metavar="DIR", help="write mp_params.svh into DIR")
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
