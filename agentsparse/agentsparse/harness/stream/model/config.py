"""Parameters of the stream harness: the only place they are defined.

``rtl/gen/st_params.svh`` is generated from :data:`PARAMS` (``python -m
agentsparse.harness.stream.model.config --emit DIR``) and committed; a run with overrides
writes its own header into its build directory. Every module, golden model, testbench and
build script takes its widths from here (through :func:`params`), never from a literal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PARAMS: dict[str, Any] = {
    "IN_W": 32,  # bits per input word (a multiple of 8)
    "OUT_W": 64,  # bits per output word (a multiple of 8); one of IN_W, OUT_W divides the other
    "CFG_W": 32,  # cfg_user bits
    "CLK_MHZ": 300,  # clock the coefficients are converted at (and the kernel's target)
}

# Fixed widths of the wrapper (counters, checksum, traffic patterns): emitted into the header
# so no module writes them as literals; not tunable.
FIXED: dict[str, int] = {
    "CNT_W": 64,  # bits per counter
    "CSUM_W": 64,  # checksum bits ({s2, s1})
    "FOLD_W": 32,  # checksum fold and running-sum bits
    # The stream kernel (memory-path kernel with stream slots), host-visible additions:
    "STAT_BASE": 0xC00,  # byte offset of the read-only stream status window (AXI-Lite)
    "STAT_MAGIC": 0x53545231,  # "STR1" at STAT_BASE: the window exists in this bitstream
    "TBL_FRAME": 0,  # side-table word: input beats per frame (0 = the job is one frame)
    "TBL_PATTERN": 1,  # side-table word: source offer pattern (0 = full rate)
}

COUNTERS = (
    "busy_cycles",  # cycles from the one after start through the out_last handshake
    "in_beats",  # input handshakes
    "out_beats",  # output handshakes
    "in_stall_cycles",  # in_valid && !in_ready (the unit holds the source back)
    "out_stall_cycles",  # out_valid && !out_ready (the consumer holds the unit back)
    "latency_cycles",  # cycles from the first input handshake to the first output handshake
)
SOURCE_MODES = ("full", "pattern", "random")  # when the source starts offering a word
CONSUMER_MODES = ("sink", "throttled", "check")  # how the consumer sets out_ready
WIDTH_RANGE = (8, 1024)


def params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Effective parameters (``PARAMS`` then ``overrides``) plus the derived ones, checked."""
    p = dict(PARAMS)
    unknown = sorted(set(overrides or {}) - set(PARAMS))
    if unknown:
        raise ValueError(f"unknown stream-harness parameters: {unknown}")
    p.update(overrides or {})
    for key in ("IN_W", "OUT_W"):
        w = p[key]
        if not isinstance(w, int) or w % 8 or not WIDTH_RANGE[0] <= w <= WIDTH_RANGE[1]:
            raise ValueError(f"{key}={w}: a multiple of 8 in {WIDTH_RANGE}")
    if p["OUT_W"] % p["IN_W"] and p["IN_W"] % p["OUT_W"]:
        raise ValueError(f"IN_W={p['IN_W']}, OUT_W={p['OUT_W']}: one must be a multiple of "
                         "the other (the baseline re-cuts the stream with asp_width)")
    if not 1 <= p["CFG_W"] <= 64:
        raise ValueError("CFG_W must be 1..64")
    p["IN_BYTES"] = p["IN_W"] // 8
    p["OUT_BYTES"] = p["OUT_W"] // 8
    p.update(FIXED)
    p["OUT_FOLDS"] = -(-p["OUT_W"] // p["FOLD_W"])  # 32-bit chunks the checksum folds
    p["N_COUNTERS"] = len(COUNTERS)
    p["STAT_W"] = p["CNT_W"] * p["N_COUNTERS"] + p["CSUM_W"]  # {checksum, counters}
    return p


def env_params(study: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The harness parameters of a testbench or golden-test process: :func:`params` of
    ``ASP_TB_ST_PARAMS`` (set by the harness's own runner; ``ASP_TB_PARAMS`` belongs to the
    memory-path drivers when both are loaded), else ``ASP_TB_PARAMS``, else the harness
    names among the study's parameters: in a study's regression its effective values
    (``ASP_PARAMS``); outside the flow (``python -m pytest model``, a plain ``make`` in a
    bench) ``study`` when given (the study's ``config.PARAMS``), else the ``model/config.py``
    of the study at or above the working directory; the harness defaults only outside any
    study. Before 2026-11-27 outside the flow it gave the defaults (``IN_W = 32``) in a
    study whose config set ``IN_W = 256``, and every wider word was refused.
    Here, not in the cocotb drivers, so a golden test reads them where cocotb is not
    installed."""
    for key in ("ASP_TB_ST_PARAMS", "ASP_TB_PARAMS"):
        if os.environ.get(key) is not None:
            return params(json.loads(os.environ[key] or "{}"))
    raw = os.environ.get("ASP_PARAMS")
    if raw:
        values: Mapping[str, Any] = json.loads(raw)
    elif study is not None:
        values = study
    else:
        values = _study_here()
    return params({k: v for k, v in values.items() if k in PARAMS})


def _study_here() -> dict[str, Any]:
    """The base parameters of the study at or above the working directory (``{}`` outside
    one, or when its config cannot be read)."""
    from agentsparse import study as study_mod
    from agentsparse.flow import params as flow_params

    try:
        return flow_params.base(study_mod.find_root())
    except Exception:  # noqa: BLE001 - outside a study, or a config that does not import
        return {}


HEADER_KEYS = ("IN_W", "OUT_W", "IN_BYTES", "OUT_BYTES", "CFG_W", *FIXED, "OUT_FOLDS",
               "N_COUNTERS", "STAT_W")


def header_text(p: dict[str, Any]) -> str:
    lines = [
        "// GENERATED by agentsparse.harness.stream.model.config; never edit by hand.",
        "`ifndef ST_PARAMS_SVH",
        "`define ST_PARAMS_SVH",
    ]
    lines += [f"`define ST_{k} {p[k]}" for k in HEADER_KEYS]
    lines += ["`endif", ""]
    return "\n".join(lines)


def emit(directory: str | Path, overrides: dict[str, Any] | None = None) -> Path:
    """Write ``st_params.svh`` for ``overrides`` into ``directory``; returns its path."""
    path = Path(directory) / "st_params.svh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header_text(params(overrides)))
    return path


COMMITTED_HEADER = Path(__file__).resolve().parents[1] / "rtl" / "gen" / "st_params.svh"


def check_committed() -> bool:
    """The committed header equals what PARAMS generates (the parameter mirror)."""
    return COMMITTED_HEADER.read_text() == header_text(params())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--emit", metavar="DIR", help="write st_params.svh into DIR")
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
