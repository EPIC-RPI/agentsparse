"""``asp bridge system check|audit`` (``docs/system-check.md``).

``check [MANIFEST] RUN_DIR [RUN_DIR ...]`` judges each run directory against the manifest
(default: ``system.toml`` of the study at ``-C`` or the current directory) and writes a
check document per run (``--out DIR``, default ``<study build dir>/system/<run name>``;
never inside a tool repository) and, inside a study, one record per run. ``--against
RUN_DIR2`` compares one run with another byte for byte instead. ``audit --describe``
prints what the manifest declares without running anything.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from agentsparse import exits

from ..errors import BridgeError

START = Path.cwd()


def register(bridge_sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = bridge_sub.add_parser("system", help="a kernel's per-step state against its "
                              "emulator (docs/system-check.md)")
    s = p.add_subparsers(dest="system_command", metavar="<system-command>")
    p.set_defaults(func=lambda args: (p.print_help(), exits.USAGE)[1])
    q = s.add_parser("check", help="teacher-forced check of run directories, with ties "
                     "explained and negative controls; or two runs byte for byte (--against)")
    q.add_argument("paths", nargs="+", metavar="[MANIFEST] RUN_DIR",
                   help="the manifest (system.toml, or its directory; default: the study's) "
                   "then one or more run directories")
    q.add_argument("--steps", help="steps to check: all (default), A-B, A,B,C or "
                   "first:K,sample:M,seed:S")
    q.add_argument("--controls", default="default", choices=("default", "all", "none"),
                   help="negative controls to run (default: the manifest's)")
    q.add_argument("--against", metavar="RUN_DIR2", help="compare the run with this one "
                   "byte for byte (two builds of the same design)")
    q.add_argument("--out", metavar="DIR", help="where the check documents go (default: "
                   "<study build dir>/system/<run name>)")
    q.add_argument("--no-record", action="store_true", help="write no record")
    q.add_argument("--json", action="store_true", help="print the check documents as JSON")
    q.set_defaults(func=cmd_check)
    q = s.add_parser("audit", help="the emulator's audit; in this version only --describe: "
                     "what the manifest declares")
    q.add_argument("manifest", nargs="?", help="system.toml or its directory (default: the "
                   "study's)")
    q.add_argument("--describe", action="store_true", help="print the probes, classes, "
                   "tolerances, quantisers, controls and regions; run nothing")
    q.add_argument("--format-only", action="store_true", help="check the manifest's format "
                   "only: the files it names (the emulator, ...) need not exist yet")
    q.set_defaults(func=cmd_audit)
    q = s.add_parser("measure", help="measure the tolerances from run directories (codes "
                     "forced equal) and write a measurement file a manifest can cite")
    q.add_argument("paths", nargs="+", metavar="[MANIFEST] RUN_DIR",
                   help="the manifest, then one or more run directories")
    q.add_argument("--out", metavar="FILE", required=True,
                   help="the measurement file to write (JSON; never in a tool repository)")
    q.set_defaults(func=cmd_measure)


def _path(p: str) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else START / q


def _is_manifest(p: Path) -> bool:
    if p.suffix == ".toml" and not p.is_file():
        raise BridgeError(f"manifest {p} does not exist")
    return (p.is_file() and p.suffix == ".toml") or (
        p.is_dir() and (p / "system.toml").is_file() and not (p / "run.json").is_file())


def _default_manifest() -> Path:
    from agentsparse import study as _study

    here = Path.cwd()
    with contextlib.suppress(_study.StudyError):
        here = _study.find_root(here)
    return here / "system.toml"


def _study_root(path: Path) -> Path | None:
    from agentsparse import study as _study

    try:
        return _study.find_root(path)
    except _study.StudyError:
        return None


def _guarded(func: Any) -> Any:
    def run(args: argparse.Namespace) -> int:
        try:
            return int(func(args))
        except BridgeError as exc:
            print(f"asp bridge system: {exc}", file=sys.stderr)
            return exits.USAGE

    return run


@_guarded
def cmd_audit(args: argparse.Namespace) -> int:
    from . import manifest as mf

    m = mf.load(_path(args.manifest) if args.manifest else _default_manifest(),
                check_files=not args.format_only)
    if args.format_only and not args.describe:
        print(f"{m.path}: format {mf.FORMAT} valid (files not checked: --format-only)")
        return exits.OK
    if not args.describe:
        print("asp bridge system audit: the audit of the emulator's arithmetic is not built "
              "in this version; --describe prints what the manifest declares",
              file=sys.stderr)
        return exits.USAGE
    print("\n".join(mf.describe(m)))
    return exits.OK


@_guarded
def cmd_measure(args: argparse.Namespace) -> int:
    from . import emulator as emu_mod
    from . import manifest as mf
    from . import measure, rundir
    from .guard import refuse_tool_checkout

    paths = [_path(p) for p in args.paths]
    mpath = paths.pop(0) if _is_manifest(paths[0]) else _default_manifest()
    if not paths:
        raise BridgeError("no run directory given")
    out = refuse_tool_checkout(_path(args.out), "measurement")
    m = mf.load(mpath)
    emu, _ = emu_mod.load(m)
    sha = rundir.sha256_file(m.root / m.emulator.rpartition(":")[0])
    doc = measure.measure(m, emu, paths, sha)
    digest = measure.write(doc, out)
    kernels = sorted({r["kernel"] for r in doc["runs"]})
    print(f"measured {len(doc['runs'])} run(s) of {', '.join(kernels)} with emulator "
          f"{sha[:12]} (a calibration on these kernels: a check of the same kernel reports "
          "its tolerances self-calibrated):")
    for qn, q in doc["quantisers"].items():
        mean = "" if q["err_mean"] is None else f", mean error {q['err_mean']:.3g}"
        print(f"  {qn}: {q['ties']} ties in {q['codes']} codes (rate {q['tie_rate']:.3g}), "
              f"largest error {q['err_max']:.3g}{mean} (from {q['source']})")
        if q.get("bias"):
            print(f"    BIAS SIGNATURE: {q['bias']}; no declaration is suggested for {qn}")
        elif not q.get("bias_checked"):
            print(f"    bias not checked at {qn}: the runs dump too few of its values "
                  f"(a values probe, at least {measure.BIAS_MIN})")
    b, h = doc["block"], doc["head"]
    print(f"  block error with every code forced: largest {b['err_max']:.3g} ({b['ulp_max']} "
          f"ulp) over {b['blocks']} blocks")
    print("  head: " + ("largest logit error at the kernel's top-2 "
                        f"{h['err_max']:.3g}" if h["err_max"] is not None
                        else "no top-2 dumped") + f"; {h['logit_ties']} logit ties in "
          f"{h['steps']} steps")
    dm = doc["divergence_margins"]
    print("  free-running divergence margins: " + (", ".join(f"{x:.3g}" for x in dm)
                                                   if dm else "none"))
    print(f"wrote {out} (sha256 {digest})")
    print(f"cite it in the manifest: [system] measurement = {{file = \"<path to {out.name}>\", "
          f"sha256 = \"{digest}\"}}")
    return exits.OK


def _out_dir(args: argparse.Namespace, root: Path | None, run: Path, many: bool) -> Path:
    from agentsparse import study as _study

    from .guard import refuse_tool_checkout

    if args.out:
        base = _path(args.out)
        out = base / run.name if many else base
    elif root is not None:
        out = _study.build_root(root) / "system" / run.name
    else:
        raise BridgeError("the manifest is in no study: give --out DIR for the check "
                          "documents")
    return refuse_tool_checkout(out, "check output")


@_guarded
def cmd_check(args: argparse.Namespace) -> int:
    from agentsparse.results import records as rec_mod

    from . import check as chk
    from . import document, record
    from . import manifest as mf

    paths = [_path(p) for p in args.paths]
    mpath = paths.pop(0) if _is_manifest(paths[0]) else _default_manifest()
    if not paths:
        raise BridgeError("no run directory given")
    m = mf.load(mpath)
    root = _study_root(m.root)
    if args.against and len(paths) != 1:
        raise BridgeError("--against compares one run directory with one other")
    outs = [_out_dir(args, root, p, len(paths) > 1) for p in paths]
    argv = ["bridge", "system", "check", str(m.path), *map(str, paths)] + (
        ["--steps", args.steps] if args.steps else []) + (
        ["--controls", args.controls] if args.controls != "default" else []) + (
        ["--against", str(_path(args.against))] if args.against else [])
    codes, docs = [], []
    for run, out in zip(paths, outs, strict=True):
        if args.against:
            res = chk.check_pair(m, run, _path(args.against))
        else:
            res = chk.check_run(m, run, steps=args.steps, controls=args.controls)
        j, _ = document.write(out, res.doc, argv)
        if not args.json:
            print("\n".join(res.lines))
            print(f"wrote {j} and {document.MD_FILE}")
        if root is not None and not args.no_record:
            rec = record.build(root, res.doc, name=m.name, check_path=j)
            rec_mod.append(root, rec)
            if not args.json:
                print(f"record {rec['id']} ({rec['tier']}, ok {str(rec['ok']).lower()}) in "
                      f"{rec_mod.records_path(root)}")
        elif not args.json:
            print("no record written (" + ("--no-record" if root is not None else
                                           "the manifest is in no study") + ")")
        codes.append(res.exit)
        docs.append(res.doc)
    if args.json:
        print(json.dumps(docs if len(docs) > 1 else docs[0], indent=1, default=str))
    if exits.FAILED in codes:
        return exits.FAILED
    return exits.GAPS if exits.GAPS in codes else exits.OK


__all__ = ["cmd_audit", "cmd_check", "register"]
