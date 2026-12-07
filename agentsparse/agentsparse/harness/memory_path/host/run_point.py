"""Card host for the memory-path kernel: run one point (the unit, and with
``--with-baseline`` the pass-through at the same output volume) and print one
``RESULT {json}`` line.

    source <xrt>/setup.sh
    python -m agentsparse.harness.memory_path.host.run_point --xclbin build/mp_krnl.xclbin \\
        --unit mp_index_gather --point '{"pattern": "scattered", "n": 4096}' --mode drain \\
        --with-baseline

One point per process on purpose: XRT keeps the xclbin lock past device close, so points
cannot share a process (``asp deploy run`` loops over processes). Every job is checked:
drain mode compares the drained output byte for byte with the golden model, every mode
compares the hardware checksum and the deterministic counters, and the register path is
checked with a value that has bit 31 set. The output region is zeroed before the run so
stale memory cannot pass for output. Exit code 0 only when every job is bit-exact.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from ..model import config, csr
from . import protocol
from .xrt_shim import Device

POLL_LIMIT = 5_000_000


def run_job(dev: Device, bank: int, job: Any, unit_index: int, mode: str, throttle: int,
            p: dict[str, Any], clk_mhz: float) -> dict[str, Any]:
    img = protocol.align(max(len(job.image), 1))
    out_len = protocol.align(max(len(job.expected), 1))
    bo = dev.alloc(img + out_len, bank)
    try:
        bo.write(job.image.ljust(img, b"\0") + bytes(out_len))
        bo.sync_to_device()
        base = bo.address
        out_base = base + img
        dev.reg_write(csr.SCRATCH, protocol.SCRATCH_TEST)
        scratch = dev.reg_read(csr.SCRATCH)
        t0 = time.perf_counter()
        dev.reg_write(csr.TBL_WADDR, 0)
        for word in job.table:
            dev.reg_write(csr.TBL_WDATA, word)
        table_ms = 1e3 * (time.perf_counter() - t0)
        for offset, value in protocol.job_registers(job, unit_index, mode, base, out_base,
                                                    throttle).items():
            dev.reg_write(offset, value)
        t0 = time.perf_counter()
        dev.reg_write(csr.CTRL, 1)
        status = 1
        for _ in range(POLL_LIMIT):
            status = dev.reg_read(csr.STATUS)
            if not status & 1:
                break
        wall_ms = 1e3 * (time.perf_counter() - t0)
        if status & 1:
            raise RuntimeError(f"job did not finish: STATUS {status:#x}")
        counters = {}
        for name in config.COUNTERS:
            off = csr.counter_offset(name)
            counters[name] = dev.reg_read(off) | dev.reg_read(off + 4) << 32
        checksum = dev.reg_read(csr.CHECKSUM) | dev.reg_read(csr.CHECKSUM + 4) << 32
        drained = None
        if mode == "drain":
            bo.sync_from_device()
            drained = bo.read(len(job.expected), img) if job.expected else b""
        raw = {"counters": counters, "checksum": checksum, "scratch": scratch}
        res = protocol.judge(job, raw, p, mode, drained, clk_mhz)
        res.update(table_load_ms=table_ms, wall_ms=wall_ms, base=base)
        return res
    finally:
        bo.free()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--build-json", help="the build's build.json (default: beside --xclbin)")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--point", default="{}", help="the unit's knobs, JSON")
    ap.add_argument("--job-ref", help="module::func or file.py::func building the Job")
    ap.add_argument("--mode", default="sink", choices=sorted(config.CONSUMER_MODES))
    ap.add_argument("--throttle", type=lambda s: int(s, 0), default=protocol.DEFAULT_THROTTLE)
    ap.add_argument("--with-baseline", action="store_true")
    ap.add_argument("--baseline-ref", help="/abs/file.py::func stating the baseline job "
                    "(study [harness] baseline_job); default: the same output volume")
    ap.add_argument("--clk-mhz", type=float, help="kernel clock of the bitstream")
    args = ap.parse_args(argv)

    build = json.loads(Path(args.build_json or Path(args.xclbin).with_name("build.json"))
                       .read_text())
    p, units, name = build["params"], build["units"], build["name"]
    clk = args.clk_mhz or build.get("achieved_mhz") or build["clk_mhz"]
    if args.unit not in units:
        print(f"unit {args.unit} is not in this bitstream ({units})", file=sys.stderr)
        return 2
    job = protocol.build_job(args.unit, json.loads(args.point), p, args.job_ref)
    from datetime import datetime

    from agentsparse.results.card_identity import loaded_on_card

    started = datetime.now().astimezone().isoformat(timespec="seconds")
    dev = Device(args.card)
    runs = []
    try:
        dev.load_xclbin(args.xclbin)
        dev.open_cu(f"{name}:{name}_1")
        magic = dev.reg_read(csr.MAGIC)
        if magic != csr.MAGIC_VALUE:
            raise RuntimeError(f"MAGIC {magic:#x}: wrong bitstream")
        geom = dev.reg_read(csr.GEOMETRY)
        if geom != csr.geometry(p, len(units)):
            raise RuntimeError(f"GEOMETRY {geom:#x} does not match build.json")
        try:
            bank = dev.arg_bank(name, 0)
        except Exception:
            bank = build["bank"]
        res = run_job(dev, bank, job, units.index(args.unit), args.mode, args.throttle, p, clk)
        res["role"] = "baseline" if args.unit == units[0] else "candidate"
        if args.with_baseline and args.baseline_ref:
            res["baseline_ref"] = args.baseline_ref  # the comparison it is part of
        runs.append(res)
        if args.with_baseline:
            bjob = protocol.baseline_job(job, p, ref=args.baseline_ref)
            bres = run_job(dev, bank, bjob, 0, args.mode, args.throttle, p, clk)
            bres["role"] = "baseline"
            bres["paired"] = True
            if args.baseline_ref:
                bres["baseline_ref"] = args.baseline_ref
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
