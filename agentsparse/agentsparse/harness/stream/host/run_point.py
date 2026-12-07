"""Card host for the stream kernel: run one point (the stream unit in its slot and, with
``--with-baseline``, the same input through the ``st_passthrough`` slot) and print one
``RESULT {json}`` line.

    source <xrt>/setup.sh
    python -m agentsparse.harness.stream.host.run_point --xclbin build/st_krnl.xclbin \\
        --point '{"st_unit": "st_rle", "n": 4096, "mean_run": 4, "frames": 4}' \\
        --mode drain --with-baseline

The memory-path host does the job (``memory_path.host.run_point.run_job``: buffers,
registers, table, start, poll, counters, checksum, drained output, judged against the
golden model); this adds the stream kernel's status window (``model/status.py``: the
unit-side counters, first-in to first-out latency and checksum), judged too. One point per
process, as the memory-path host (XRT keeps the xclbin lock past device close). The
stream widths come from the build's ``build.json`` (``stream_params``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.host import protocol as mp_protocol
from agentsparse.harness.memory_path.host.run_point import run_job
from agentsparse.harness.memory_path.model import csr

from ..model import config, status
from . import protocol


def read_status(dev: Any) -> dict[str, Any]:
    magic = dev.reg_read(config.FIXED["STAT_BASE"])
    if magic != config.FIXED["STAT_MAGIC"]:
        raise RuntimeError(f"status window magic {magic:#x}: not a stream kernel")
    counters = {}
    for name in config.COUNTERS:
        off = status.counter_offset(name)
        counters[name] = dev.reg_read(off) | dev.reg_read(off + 4) << 32
    csum = dev.reg_read(status.CHECKSUM) | dev.reg_read(status.CHECKSUM + 4) << 32
    return {"counters": counters, "checksum": csum}


def one(dev: Any, bank: int, point: dict[str, Any], units: list[str], mode: str,
        throttle: int, p: dict[str, Any], st: dict[str, Any], clk: float) -> dict[str, Any]:
    job = protocol.slot_job(point, p)
    expect = protocol.slot_expect(point, p)
    res = run_job(dev, bank, job, units.index(job.unit), mode, throttle, p, clk)
    res.update(protocol.judge_stream(read_status(dev), expect, st, clk))
    res["bit_exact"] = res["bit_exact"] and res["stream_ok"]
    res["mismatches"] += res["stream_mismatches"]
    return res


def main(argv: list[str] | None = None) -> int:
    from agentsparse.harness.memory_path.host.xrt_shim import Device

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--build-json", help="the build's build.json (default: beside --xclbin)")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--point", required=True, help="the stream point (st_unit and knobs), JSON")
    ap.add_argument("--mode", default="sink", choices=("sink", "drain", "throttled"))
    ap.add_argument("--throttle", type=lambda s: int(s, 0),
                    default=mp_protocol.DEFAULT_THROTTLE)
    ap.add_argument("--with-baseline", action="store_true")
    ap.add_argument("--clk-mhz", type=float)
    args = ap.parse_args(argv)
    build = json.loads(Path(args.build_json or Path(args.xclbin).with_name("build.json"))
                       .read_text())
    os.environ[protocol.ENV_PARAMS] = json.dumps(build.get("stream_overrides", {}))
    p, units, name = build["params"], build["units"], build["name"]
    st = protocol.stream_params()
    clk = args.clk_mhz or build.get("achieved_mhz") or build["clk_mhz"]
    point = json.loads(args.point)
    from datetime import datetime

    from agentsparse.results.card_identity import loaded_on_card

    started = datetime.now().astimezone().isoformat(timespec="seconds")
    dev = Device(args.card)
    runs = []
    try:
        dev.load_xclbin(args.xclbin)
        dev.open_cu(f"{name}:{name}_1")
        if dev.reg_read(csr.MAGIC) != csr.MAGIC_VALUE:
            raise RuntimeError("memory-path MAGIC wrong: wrong bitstream")
        if dev.reg_read(csr.GEOMETRY) != csr.geometry(p, len(units)):
            raise RuntimeError("GEOMETRY does not match build.json")
        try:
            bank = dev.arg_bank(name, 0)
        except Exception:
            bank = build["bank"]
        res = one(dev, bank, point, units, args.mode, args.throttle, p, st, clk)
        res["role"] = "baseline" if point["st_unit"] == "st_passthrough" else "candidate"
        runs.append(res)
        if args.with_baseline:
            bres = one(dev, bank, {**point, "st_as_baseline": True}, units, args.mode,
                       args.throttle, p, st, clk)
            bres.update(role="baseline", paired=True)
            runs.append(bres)
        # which xclbin the card holds while this process still has it open (under the
        # run's lock): the record's identity check (results.card_identity.loaded_check)
        loaded = loaded_on_card(args.card)
    finally:
        dev.close()
    ok = all(r["bit_exact"] for r in runs)
    print("RESULT " + json.dumps({"ok": ok, "xclbin": args.xclbin, "clk_mhz": clk,
                                  "bank": bank, "runs": runs, "started": started,
                                  "loaded": loaded}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
