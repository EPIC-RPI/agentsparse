"""``asp bridge info|check|slice|frames|system`` and the ``--replay`` options of
``asp regress`` / ``sweep``.

``--replay PATH [--replay-vectors N] [--replay-seed S]`` on ``regress`` and ``sweep`` is
the same as setting ``ASP_REPLAY`` / ``ASP_REPLAY_VECTORS`` / ``ASP_REPLAY_SEED``: the
options are added to the flow's parsers here and exported to the environment before the
flow runs, so every golden test, testbench, agreement script and sweep point it starts
sees the same request. A relative path is taken against the directory ``asp`` was started
in (before ``-C``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .errors import BridgeError

START = Path.cwd()


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    for name in ("regress", "sweep"):
        parser = sub.choices.get(name)
        if parser is not None:
            _add_replay(parser)

    p = sub.add_parser("bridge", help="captured tensors: inspect, check against spec, slice")
    s = p.add_subparsers(dest="bridge_command", metavar="<subcommand>")
    p.set_defaults(func=lambda args: (p.print_help(), 2)[1])

    q = s.add_parser("info", help="validate a capture and summarize it")
    q.add_argument("capture", help="capture stem, .npz, .capture.json or directory")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_info)

    q = s.add_parser("check", help="spec agreement and bit-exact quantization of a capture")
    q.add_argument("capture")
    q.add_argument("--spec", help="spec.json (default: the study's)")
    q.add_argument("--scale-rounding", choices=("div", "reciprocal"),
                   help="require this scale rounding (default: report which one matches)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_check)

    q = s.add_parser("slice", help="write a smaller capture (first columns and rows)")
    q.add_argument("capture")
    q.add_argument("--columns", type=int, required=True, help="input features to keep")
    q.add_argument("--rows", type=int, help="weight rows to keep (default: all)")
    q.add_argument("--out", required=True, help="directory for the new capture")
    q.add_argument("--name", help="stem of the new capture (default: <stem>.in<N>[_rows<R>])")
    q.set_defaults(func=cmd_slice)


    f = s.add_parser("frames", help="operator-frame captures (format operator-frames 1.0)")
    fs = f.add_subparsers(dest="frames_command", metavar="<frames-command>")
    f.set_defaults(func=lambda args: (f.print_help(), 2)[1])
    q = fs.add_parser("info", help="validate an operator-frame capture and summarize it")
    q.add_argument("capture", help="capture stem, .frames.json or .npz")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_frames_info)
    q = fs.add_parser("check", help="the unit's golden model against every frame's expected "
                      "output (the unit from the study at -C, or a framework unit); also a raw "
                      "frame log a foreign simulation wrote (<stem>.framelog.json)")
    q.add_argument("capture", help="capture stem, .frames.json or .npz; or a frame log "
                   "manifest (.framelog.json, docs/operator-frames.md)")
    q.add_argument("--unit", help="frame log: check against this unit instead of the one "
                   "the log names ('<study dir>::<unit>' or a unit of the study at -C)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_frames_check)

    from .system import cli as system_cli  # asp bridge system check|audit

    system_cli.register(s)


def _add_replay(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("replay of a captured tensor (agentsparse.bridge)")
    g.add_argument("--replay", metavar="DIR_OR_FILE",
                   help="replay this capture in golden tests, testbenches and the agreement "
                   "check (also ASP_REPLAY)")
    g.add_argument("--replay-vectors", type=int, metavar="N",
                   help="sub-sample the capture to N vectors (also ASP_REPLAY_VECTORS)")
    g.add_argument("--replay-seed", type=int, metavar="S",
                   help="seed of the sub-sampling, default 0 (also ASP_REPLAY_SEED)")
    inner = parser.get_default("func")

    def run(args: argparse.Namespace) -> int:
        from . import replay

        if args.replay:
            path = Path(args.replay)
            os.environ[replay.ENV] = str(path if path.is_absolute() else START / path)
        if args.replay_vectors is not None:
            os.environ[replay.ENV_VECTORS] = str(args.replay_vectors)
        if args.replay_seed is not None:
            os.environ[replay.ENV_SEED] = str(args.replay_seed)
        try:
            req = replay.request()
            if req is not None:
                replay.describe(req)  # fail here, before any step, on a bad capture path
        except BridgeError as exc:
            print(f"asp: {exc}")
            return 2
        return int(inner(args))

    parser.set_defaults(func=run)


def _guard(func: Any) -> Any:
    def run(args: argparse.Namespace) -> int:
        try:
            return int(func(args))
        except BridgeError as exc:
            print(f"asp bridge: {exc}", file=sys.stderr)
            return 1

    return run


def _summary(cap: Any) -> dict[str, Any]:
    m = cap.manifest
    return {"capture": str(cap.stem), "model": m.get("model"), "module": m.get("module"),
            "samples": cap.samples, "n_in": cap.n_in, "weight_rows": cap.rows,
            "policy": m.get("policy"), "spec": (m.get("spec") or {}).get("numerics"),
            "derived": m.get("derived"),
            "arrays": {k: [list(v.shape), str(v.dtype)] for k, v in cap.arrays.items()}}


@_guard
def cmd_info(args: argparse.Namespace) -> int:
    from .capture import load

    out = _summary(load(args.capture))
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"{out['capture']}: {out['model']} {out['module']}, {out['samples']} samples x "
          f"{out['n_in']} features, {out['weight_rows']} weight rows")
    print(f"  policy {out['policy']}; spec {out['spec']}")
    for k, (shape, dtype) in out["arrays"].items():
        print(f"  {k:<13} {dtype:<8} {shape}")
    return 0


@_guard
def cmd_frames_info(args: argparse.Namespace) -> int:
    from . import opframes

    out = opframes.summary(opframes.read(_arg_path(args.capture)))
    if args.json:
        print(json.dumps(out, indent=1, default=str))
        return 0
    print(f"{out['capture']}: {out['format']}, unit {out['unit']}, {out['frames']} frames in "
          f"{out['calls']} call(s) over {out['resident_arrays']} resident array(s), "
          f"{out['reads']} reads of {out['reads_bytes']} bytes declared")
    if out["frame_values"]:
        print(f"  per-frame values {', '.join(out['frame_values'])}")
    for k, v in out["identity"].items():
        print(f"  {k:<6} {v}")
    print(f"  provenance {json.dumps(out['provenance'])}")
    return 0


def _unit_for(name: str) -> Any:
    from agentsparse import study as _study
    from agentsparse.harness.operator import units

    try:
        root = _study.find_root()
    except _study.StudyError:
        root = None
    try:  # inside a study its own unit of that name wins (units.resolve)
        return units.resolve(name, root)
    except KeyError:
        raise BridgeError(f"unit {name} is not a framework unit; run from its study "
                          "(-C)") from None


def cmd_framelog_check(args: argparse.Namespace) -> int:
    """A raw frame log (``bridge.framelog``): exit 0 when every logged output frame equals
    the unit's golden model on the logged input and the image the log names."""
    from . import framelog

    log = framelog.read(_arg_path(args.capture))
    unit = _unit_for(args.unit or log.unit)
    out = framelog.check(log, unit)
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    else:
        print(f"{log.path}: {out['equal']} of {out['frames']} logged frames equal "
              f"{unit.name}'s golden model (frame log, {len(log.calls())} call(s))")
        for b in out["first"]:
            print(f"  frame {b['frame']} (call {b['call']}): output byte {b['byte']} golden "
                  f"{b['golden']}, logged {b['logged']}")
    return 1 if out["mismatched"] else 0


@_guard
def cmd_frames_check(args: argparse.Namespace) -> int:
    """Exit 0 when the unit's golden model reproduces every frame, 1 otherwise."""
    from . import framelog, opframes

    if framelog.is_log(_arg_path(args.capture)):
        return cmd_framelog_check(args)
    if getattr(args, "unit", None):
        raise BridgeError("--unit is for a frame log; a capture names its unit")
    cap = opframes.read(_arg_path(args.capture))
    unit = _unit_for(cap.unit)
    bad = opframes.check(cap, unit.golden)
    out = {"capture": str(cap.path), "unit": cap.unit, "frames": cap.n_frames,
           "mismatched": len(bad), "first": bad[:5]}
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    else:
        print(f"{cap.path}: {cap.n_frames - len(bad)} of {cap.n_frames} frames equal "
              f"{cap.unit}'s golden model")
        for b in bad[:5]:
            print(f"  frame {b['frame']} {b['identity']}: output {b['first_index']} golden "
                  f"{b['golden']}, capture {b['expected']}")
    return 1 if bad else 0


def _arg_path(p: str) -> str:
    """A capture path given on the command line, against the directory asp started in."""
    return str(p if Path(p).is_absolute() else START / p)


@_guard
def cmd_check(args: argparse.Namespace) -> int:
    from .capture import load
    from .quant import check
    from .spec import check_spec, load_spec, spec

    cap = load(args.capture)
    sp = load_spec(args.spec) if args.spec else spec()
    if sp is None:
        raise BridgeError("no spec.json in this study; pass --spec FILE")
    problems = check_spec(cap, sp)
    quant = check(cap, sp, scale_rounding=args.scale_rounding) if sp.fixed_point else {}
    out = {"capture": str(cap.stem), "spec": str(sp.path), "problems": problems, "quant": quant}
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        for p in problems:
            print(f"spec disagreement: {p}")
        if quant.get("checked"):
            print(f"quantization bit-exact ({', '.join(quant['checked'])}) with "
                  f"scale_rounding={quant['rounding']}, law {quant.get('law')}")
        else:
            print("quantization: the capture holds no integer arrays to check")
        print("OK" if not problems else f"{len(problems)} disagreement(s)")
    return 0 if not problems else 1


@_guard
def cmd_slice(args: argparse.Namespace) -> int:
    from .capture import load, slice_capture

    stem = slice_capture(load(args.capture), args.out, columns=args.columns, rows=args.rows,
                         name=args.name)
    print(f"wrote {stem}.npz and {stem.name}.capture.json")
    return 0
