"""``asp memplan PLAN.toml``: place a design's residents on the card's memories and price
a token (``docs/memplan.md``). No record: a plan is arithmetic over stated inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agentsparse import exits


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "memplan", help="card memory plan: residents -> HBM pseudo-channels, DDR banks, "
        "PLRAM; capacity, masters, bytes a token, tokens/s ceiling, sp= lines (no record)")
    p.add_argument("plan", help="the plan file (TOML; docs/memplan.md, examples in "
                   "docs/examples/memplan_*.toml)")
    p.add_argument("--set", action="append", default=[], metavar="K=V",
                   help="pin a sweep axis or a parameter (repeatable)")
    p.add_argument("--card", metavar="NAME|FILE",
                   help="card data (default: the plan's card, data/u280.toml)")
    p.add_argument("--detail", action="store_true",
                   help="the whole picture of every point (default for a single point)")
    p.add_argument("--link", action="store_true",
                   help="one point: print the [connectivity] sp= lines (and the operator "
                   "shell's --engines options) for the placed masters")
    p.add_argument("--json", nargs="?", const="-", metavar="FILE",
                   help="write the results as JSON (to FILE, or standard output)")
    p.set_defaults(func=cmd_memplan)


def _value(text: str) -> Any:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def cmd_memplan(args: argparse.Namespace) -> int:
    from . import public, run
    from .link import connectivity, engine_options
    from .report import detail, table

    fixed = {}
    for item in args.set:
        k, sep, v = item.partition("=")
        if not sep or not k:
            print(f"asp memplan: --set {item!r}: K=V", file=sys.stderr)
            return exits.USAGE
        fixed[k.strip()] = _value(v.strip())
    try:
        plan, results = run(args.plan, fixed, args.card)
    except (ValueError, OSError) as exc:
        print(f"asp memplan: {exc}", file=sys.stderr)
        return exits.USAGE
    if not results:
        print("asp memplan: no point to plan", file=sys.stderr)
        return exits.USAGE
    if args.json:
        text = json.dumps([public(r) for r in results], indent=1, default=str)
        if args.json == "-":
            print(text)
        else:
            Path(args.json).write_text(text + "\n")
    if args.json != "-":
        if len(results) == 1 or args.detail:
            print("\n\n".join(detail(plan.title, r) for r in results))
        else:
            print(table(plan.title, results))
            print("(one point in full: --set every sweep axis, or --detail)")
    if args.link:
        if len(results) != 1:
            print("asp memplan: --link needs one point (--set every sweep axis)",
                  file=sys.stderr)
            return exits.USAGE
        r = results[0]
        try:
            text = connectivity(plan, r["_placement"])
            opts = engine_options(plan, r["_point"], r["_placement"])
        except ValueError as exc:
            print(f"asp memplan: {exc}", file=sys.stderr)
            return exits.FAILED
        print("\n# v++ link configuration (asp memplan)\n" + text, end="")
        for o in opts:
            print(o)
    return exits.OK if all(r["ok"] for r in results) else exits.FAILED
