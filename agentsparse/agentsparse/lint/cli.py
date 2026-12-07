"""``asp lint`` subcommand."""

from __future__ import annotations

import argparse
import json
import sys

from agentsparse import exits
from agentsparse.study import StudyError

from . import core, rules, versions


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "lint",
        help="hardware-style rules, golden mirror, walkthrough coverage",
        description="Check the understandable-hardware contract (hardware-style.md). Exit code "
        "0 only when there are no unwaived violations.",
    )
    p.add_argument("--json", action="store_true", help="print the structured result")
    p.add_argument("--rules", action="store_true",
                   help="list the rules, how completely each is checked, and the limits")
    p.add_argument("--files", nargs="+", metavar="PATH",
                   help="lint these files or directories with the per-file rules (no study "
                   "needed; G2-G4 are skipped)")
    p.add_argument("-y", "--include-dir", action="append", default=[], metavar="DIR",
                   help="in --files mode, also look for instantiated modules and included "
                   "headers in DIR (repeatable); the directories of the --files arguments are "
                   "searched too")
    p.add_argument("--profile", choices=core.PROFILES, default="house",
                   help="in --files mode, the rule set: house (every rule, default) or "
                   "foreign (generated or third-party RTL: P1 parse, S6, S13, S14, S15 only; "
                   "no header, naming, style or format rule)")
    p.add_argument("--max-module-statements", type=int, default=None, metavar="N",
                   help="S10 ceiling in --files mode, in statements (default 120; a study "
                   "uses [style] max_module_statements)")
    p.add_argument("--no-tools", action="store_true",
                   help="skip the tool checks (S11 Verilator lint and verible, S6 across the "
                   "hierarchy, S13, S14); the rules on Verilator's tree still run")
    p.add_argument("--hls-build", metavar="DIR",
                   help="scan an HLS build (a TAPA work directory or a Vitis HLS solution) for "
                   "two co-simulation-only hang classes: HS1 a pipelined task loop that holds "
                   "a word until the next command, HS2a/HS2b a read scheduled before or with "
                   "its request (docs/verification.md, 'Two HLS hangs only co-simulation "
                   "shows'); no study needed")
    p.add_argument("--waivers", metavar="FILE",
                   help="with --hls-build: [[waiver]] rule, module, where, reason (TOML)")
    exits.add_strict(p)
    p.set_defaults(func=handler)


def _hls(args: argparse.Namespace) -> int:
    from . import hlsscan

    try:
        waivers = hlsscan.load_waivers(args.waivers) if args.waivers else []
        res = hlsscan.scan(args.hls_build, waivers)
    except (ValueError, OSError) as exc:
        print(f"asp lint: {exc}", file=sys.stderr)
        return 2
    ok = not any(not f.waived for f in res.findings)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if ok else 1
    for f in res.findings:
        print(f"{'WAIVED (' + f.waived + ') ' if f.waived else ''}{f.head()}\n  {f.message}\n"
              f"  in {f.file}")
    for w in res.unused_waivers:
        print(f"note: waiver {w['rule']} {w['module']}"
              + (f" ({w['where']})" if w.get("where") else "") + " matched no finding (stale?)")
    print(res.summary())
    if res.findings:
        print("rules and fixes: docs/verification.md, 'Two HLS hangs only co-simulation shows'")
    return 0 if ok else 1


def handler(args: argparse.Namespace) -> int:
    if args.rules:
        print(rules.table())
        return 0
    if args.hls_build:
        return _hls(args)
    if args.waivers:
        print("asp lint: --waivers needs --hls-build (a study's waivers are in study.toml)",
              file=sys.stderr)
        return 2
    try:
        if args.files:
            report = core.lint_files(args.files,
                                     max_module_statements=args.max_module_statements,
                                     run_tools=not args.no_tools,
                                     include_dirs=args.include_dir, profile=args.profile)
        else:
            if args.profile != "house":
                print("asp lint: --profile needs --files (a study is linted in house style)",
                      file=sys.stderr)
                return 2
            report = core.lint_study(None, run_tools=not args.no_tools)
    except (StudyError, FileNotFoundError, core.LintInputError) as exc:
        print(f"asp lint: {exc}", file=sys.stderr)
        return 2
    # a tool S11 runs is absent (not asked away with --no-tools): passed with gaps, exit 3;
    # the rules on Verilator's tree (S1, S3-S7, S9, S10) run with --no-tools too
    absent = [] if args.no_tools else sorted(t for t, v in report.tools.items()
                                             if v == "absent")
    gaps = list(dict.fromkeys([*absent, *report.gaps]))
    rc = exits.code(report.ok, bool(gaps), args.strict)
    if args.json:
        print(json.dumps({**report.to_dict(), "gaps": gaps}, indent=2))
        return rc
    for v in report.violations:
        print(v.format())
    for w in report.waivers:
        print(f"waiver: {w['file']} {','.join(w['rules'])}: {w['reason']} "
              f"({w['matched']} matched)")
    for note in report.notes:
        print(f"note: {note}")
    for line in versions.lines(report):
        print(line)
    print(report.summary())
    if report.ok and gaps:
        what = [f"{', '.join(absent)} absent, the checks they run (S11; yosys: S6 across the "
                "hierarchy) did not run"] if absent else []
        what += [g for g in report.gaps if g not in absent
                 and not (g.startswith("verilator ") and "verilator" in absent)]
        if "verilator" in absent:
            what.append("without Verilator's tree S1, S3-S7, S9 and S10 did not run either")
        print("LINT PASSED WITH GAPS: " + "; ".join(what)
              + (" (--strict: failed)" if args.strict else ""))
    return rc
