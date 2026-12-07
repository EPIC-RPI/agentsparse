"""``asp xclbin info|check|run|record``: any xclbin, read, checked against the card, run from a
job file, or a run its own host program made recorded from its log
(``docs/foreign-xclbin.md``)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from agentsparse import exits


def register(sub: Any) -> None:
    p = sub.add_parser("xclbin", help="read, check and run any xclbin (ours or foreign)",
                       description=__doc__)
    s = p.add_subparsers(dest="xclbin_cmd", metavar="<info|check|run|record>")

    i = s.add_parser("info", help="kernels, arguments and their memories, clocks, resources;"
                                  " whether it loads on the card as it is now")
    i.add_argument("xclbin")
    i.add_argument("--json", action="store_true", help="the whole view as JSON")
    i.add_argument("--no-card", action="store_true",
                   help="do not read the card (no xbutil); no loadability verdict")
    i.add_argument("--device", default="0", help="card index or BDF (default 0)")
    i.set_defaults(func=cmd_info)

    c = s.add_parser("check", help="exit 0 when the xclbin can load on the card now (by "
                                   "interface UUID), 1 when it cannot")
    c.add_argument("xclbin")
    c.add_argument("--device", default="0")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_check)

    r = s.add_parser("run", help="run a job file (buffers from files, scalars, one kernel "
                                 "run, buffers back to files) under the card lock; one "
                                 "fpga record")
    r.add_argument("job", help="job file (.toml or .json)")
    r.add_argument("--dry-run", action="store_true",
                   help="read the xclbin and the job and print the plan; no card, no record")
    r.add_argument("--no-record", action="store_true")
    r.add_argument("--lock", default=None, help="card lock file (default: the workspace's)")
    r.add_argument("--lock-timeout", type=float, default=600.0, metavar="S")
    r.set_defaults(func=cmd_run)

    h = s.add_parser("record", help="one fpga record (harness foreign) of a run made by a "
                                    "foreign host program, from its log")
    h.add_argument("--host-log", required=True, metavar="LOG", help="the program's log")
    h.add_argument("--xclbin", required=True, help="the xclbin the program ran")
    h.add_argument("--host-binary", required=True, metavar="BIN", help="the program that ran")
    h.add_argument("--kernel", default=None, help="the kernel (default: the xclbin's only one)")
    h.add_argument("--metric", nargs=3, action="append", default=[],
                   metavar=("NAME", "UNIT", "REGEX"),
                   help="a number from the log: the first match of REGEX (multi-line), its "
                        "first group; repeatable")
    h.add_argument("--scale", nargs=2, action="append", default=[], metavar=("NAME", "FACTOR"),
                   help="multiply metric NAME by FACTOR (1e-3: ns to us)")
    h.add_argument("--pass", dest="passed", default=None, metavar="REGEX",
                   help="a log line saying one output equals its reference")
    h.add_argument("--fail", dest="failed", default=None, metavar="REGEX",
                   help="a log line saying one output differs")
    h.add_argument("--param", nargs=2, action="append", default=[], metavar=("NAME", "VALUE"))
    h.add_argument("--command", default=None, help="the command line that ran")
    h.add_argument("--started", default=None, help="when the run started (ISO time)")
    h.add_argument("--to", default=None, help="records file or study directory (default: the "
                                              "study the working directory is in)")
    h.add_argument("--study", default=None)
    h.add_argument("--visibility", default=None, choices=["open", "private"])
    h.add_argument("--variant", default=None)
    h.add_argument("--workload", default=None)
    h.add_argument("--note", default=None)
    h.add_argument("--dry-run", action="store_true", help="print the record; append nothing")
    h.set_defaults(func=cmd_record)
    p.set_defaults(func=lambda a: (p.print_help(), exits.USAGE)[1])


def _device(v: str) -> str | int:
    return int(v) if v.isdigit() else v


def cmd_info(args: argparse.Namespace) -> int:
    from agentsparse.hwtools import xclbin as xb

    try:
        inf = xb.info(args.xclbin)
    except xb.XclbinError as exc:
        print(f"asp xclbin info: {exc}", file=sys.stderr)
        return exits.USAGE
    compat = None
    if not args.no_card:
        state = xb.card_state()
        compat = xb.compatibility(inf, state, _device(args.device))
        if state.get("error"):
            compat["why"] = f"card not read: {state['error']}"
    if args.json:
        print(json.dumps({**inf, "compatibility": compat}, indent=1))
    else:
        print(xb.format_info(inf, compat))
    return exits.OK


def cmd_check(args: argparse.Namespace) -> int:
    from agentsparse.hwtools import xclbin as xb

    try:
        inf = xb.info(args.xclbin, digest=False)
    except xb.XclbinError as exc:
        print(f"asp xclbin check: {exc}", file=sys.stderr)
        return exits.USAGE
    state = xb.card_state()
    if state.get("error"):
        print(f"asp xclbin check: card not read: {state['error']}", file=sys.stderr)
        return exits.GAPS
    compat = xb.compatibility(inf, state, _device(args.device))
    if args.json:
        print(json.dumps(compat, indent=1))
    else:
        verdict = "LOADABLE" if compat["loadable"] else "NOT LOADABLE"
        print(f"{verdict}: {compat['why']}")
        print(f"  xclbin platform {compat.get('xclbin_platform')}, card shell "
              f"{compat.get('card_shell')} (names are not compared)")
    return exits.OK if compat["loadable"] else exits.FAILED


def cmd_record(args: argparse.Namespace) -> int:
    from pathlib import Path

    from agentsparse.results.validate import RecordError

    from . import hostlog

    scale = {}
    try:
        scale = {n: float(f) for n, f in args.scale}
    except ValueError as exc:
        print(f"asp xclbin record: --scale: {exc}", file=sys.stderr)
        return exits.USAGE
    names = {n for n, _u, _r in args.metric}
    unknown = sorted(set(scale) - names)
    if unknown:
        print(f"asp xclbin record: --scale names no --metric: {unknown}", file=sys.stderr)
        return exits.USAGE

    def value(v: str) -> Any:
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v

    run = hostlog.HostRun(
        log=Path(args.host_log), xclbin=Path(args.xclbin), host_binary=Path(args.host_binary),
        metrics=[hostlog.Metric(n, u, r, scale.get(n, 1.0)) for n, u, r in args.metric],
        passed=args.passed, failed=args.failed, kernel=args.kernel, command=args.command,
        started=args.started, to=Path(args.to) if args.to else None, study=args.study,
        visibility=args.visibility, variant=args.variant, workload=args.workload,
        note=args.note, params={n: value(v) for n, v in args.param})
    try:
        if args.dry_run:
            rec, target = hostlog.build(run)
            print(json.dumps(rec, indent=1))
            print(f"(dry run: not appended to {target})")
            return exits.OK
        rec, path = hostlog.write(run)
    except (hostlog.HostLogError, RecordError) as exc:
        print(f"asp xclbin record: {exc}", file=sys.stderr)
        return exits.USAGE
    m = rec["metrics"]
    shown = ", ".join(f"{k} {v['value']} {v['unit']}" for k, v in m.items())
    print(f"record {rec['id']} -> {path}\n  {shown}")
    return exits.OK if rec["ok"] else exits.FAILED


def cmd_run(args: argparse.Namespace) -> int:
    from agentsparse.hwtools import xclbin as xb

    from . import job as jobmod
    from . import runner

    try:
        job = jobmod.load(args.job)
        if args.dry_run:
            inf, plan = runner.prepare(job)
            print(f"job {job.path} (sha256 {job.sha256[:12]})")
            print(f"xclbin {inf.get('path', job.xclbin)} uuid {inf['xclbin_uuid']}, "
                  f"kernel {plan.kernel} instance {plan.instance}, clock "
                  f"{(inf.get('kernel_clock') or {}).get('achieved_mhz')} MHz")
            print(f"mode {plan.mode}" + (f", unset {', '.join(plan.unset)} ({job.unset_why})"
                                         if plan.unset else ""))
            warnings = inf.get("warnings") or []
            if warnings:
                print(f"xclbin warnings ({len(warnings)}; asp xclbin info explains them):")
                for w in warnings:
                    print(f"  ! {w}")
            for b in plan.buffers:
                tag = "mem" if b.placed else f"{b.index:>3}"
                at = "" if b.must_be_at is None else f" at 0x{b.must_be_at:x} (absolute)"
                print(f"  [{tag}] {b.name:<40} {b.size:>12} B on {b.memory:<8}{at} "
                      f"fills {len(b.fills)}, reads {len(b.reads)}")
                for alias, index in b.aliases:
                    print(f"  [{index:>3}] {alias:<40} the same buffer as {b.name}")
            for n, i, raw, v in plan.scalars:
                print(f"  [{i:>3}] {n:<40} = {v!r} ({raw.hex()})")
            if plan.raw is not None:
                def show(w: jobmod.RegWrite) -> str:
                    what = f"0x{w.value:x}" if w.value is not None else (
                        f"low word of {w.low}'s address" if w.low else
                        f"high word of {w.high}'s address")
                    return f"0x{w.offset:03x} <- {what}"
                for w in plan.raw.writes:
                    print(f"  write {show(w)}")
                print(f"  start 0x{plan.raw.start[0]:03x} <- 0x{plan.raw.start[1]:x}; poll "
                      f"0x{plan.raw.done[0]:03x} for mask 0x{plan.raw.done[1]:x}, at most "
                      f"{job.timeout_s:g} s")
                for w in plan.raw.after:
                    print(f"  then  {show(w)}")
                for r in plan.raw.reads:
                    print(f"  read  0x{r.offset:03x} as {r.name}")
            print("  before the fills: " + (
                "the control word at 0x0 must be idle (bit 2)" if plan.reads_idle else
                "idle not checked (no instance named of a kernel with several compute "
                "units: kernel = \"name:{instance}\")" if plan.instances > 1 else
                "idle not checked (no standard control word declared: "
                "[raw] standard_control = true)"))
            print(f"outputs -> {job.outdir}")
            return exits.OK
        out = runner.run(job, lock_path=args.lock, lock_timeout_s=args.lock_timeout,
                         record=not args.no_record)
    except (jobmod.JobError, xb.XclbinError) as exc:
        print(f"asp xclbin run: {exc}", file=sys.stderr)
        return exits.USAGE
    except runner.RunError as exc:
        print(f"asp xclbin run: {exc}", file=sys.stderr)
        return exits.FAILED
    res = out.result
    print(f"{'RAN' if out.ran else 'FAILED'} {job.name}: kernel {res.get('kernel_s')} s, "
          f"load {res.get('load_s')} s, h2d {res.get('h2d_s')} s, d2h {res.get('d2h_s')} s"
          + ("" if out.ran else f" ({res.get('error')})"))
    for name, v in (res.get("registers") or {}).items():
        print(f"  register {name} = {v} (0x{v:x})")
    for name, c in out.checks.items():
        print(f"  {name}: {'equal' if c.get('equal') else 'DIFFERS'} "
              f"({c.get('bytes')} B{', ' + c['why'] if c.get('why') else ''})")
    if out.card_lock:
        print(f"card lock {out.card_lock}")
    if out.record:
        print(f"record {out.record['id']} -> {out.records_file}")
    print(f"outputs and run.json in {job.outdir}")
    return exits.OK if out.ok else exits.FAILED
