"""``asp lib``: the library catalogue (``agentsparse.harness.lib.catalogue``).

    asp lib list                       every module, one line each, with its origin
    asp lib find <words>...            modules whose name, function or keywords match
    asp lib show <module>              the data sheet (origin, ports, parameters, cost)
    asp lib snippet <module> [--set P=V ...]   an instance to paste
    asp lib verify [--fetch]           vendored files against their pin
"""

from __future__ import annotations

import argparse


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("lib", help="library modules: list, find, show, snippet, verify",
                       description=__doc__.split("\n\n")[0])
    s = p.add_subparsers(dest="lib_cmd", metavar="<action>")
    s.add_parser("list", help="every library module")
    f = s.add_parser("find", help="modules matching words")
    f.add_argument("words", nargs="+")
    sh = s.add_parser("show", help="a module's data sheet")
    sh.add_argument("module")
    sh.add_argument("--json", action="store_true")
    sn = s.add_parser("snippet", help="an instantiation template")
    sn.add_argument("module")
    sn.add_argument("--set", action="append", default=[], metavar="P=V",
                    help="parameter value in the template")
    v = s.add_parser("verify", help="vendored files against the pin")
    v.add_argument("--fetch", action="store_true", help="also against upstream (network)")
    p.set_defaults(func=_run)


def _run(args: argparse.Namespace) -> int:
    import json

    from agentsparse.harness.lib import catalogue, vendor

    cmd = args.lib_cmd or "list"
    if cmd == "list":
        for s in catalogue.all_sheets():
            print(f"{s['name']:<22} {catalogue.origin_short(s):<44} "
                  f"{s.get('category', ''):<10} {s.get('function', '')}")
        return 0
    if cmd == "find":
        hits = catalogue.find(args.words)
        for score, s in hits:
            print(f"{s['name']:<24} {score}/{len(args.words)}  {s.get('function', '')}")
        if not hits:
            print("no library module matches; say why none fits in the contract's module plan")
        return 0 if hits else 1
    try:
        if cmd == "show":
            print(json.dumps(catalogue.load(args.module), indent=2) if args.json
                  else catalogue.show(args.module))
            return 0
        if cmd == "snippet":
            bad = [kv for kv in args.set if "=" not in kv]
            if bad:  # the message study.parse_sets gives; the values stay text here
                print(f"asp lib: --set expects NAME=VALUE, got {bad[0]!r}")
                return 2
            over = dict(kv.split("=", 1) for kv in args.set)
            print(catalogue.snippet(args.module, over))
            return 0
    except KeyError as exc:
        print(f"asp lib: {exc.args[0]}")
        return 2
    if cmd == "verify":
        return vendor.main(["verify", *(["--fetch"] if args.fetch else [])])
    return 2
