"""``asp export rtl|cmodel``: a unit's hardware for somebody else's flow (docs/export.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentsparse import exits


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("export", help="a unit's RTL closure or C++ model for a foreign flow",
                       description="Export a unit for a third-party packer or simulator "
                       "(docs/export.md).")
    s = p.add_subparsers(dest="export_command", metavar="<subcommand>")
    p.set_defaults(func=lambda args: (p.print_help(), 2)[1])

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("unit", help="an operator unit or module of the study (-C / --study), "
                       "'<study dir>::<unit>', a framework unit (op_dense_small) or a "
                       "library cell (asp_fifo, fifo_v3)")
        q.add_argument("--out", required=True, metavar="DIR",
                       help="directory to write (new, empty, or an earlier export)")
        q.add_argument("--study", metavar="DIR", help="the study (default: the one at the "
                       "working directory)")
        q.add_argument("--set", action="append", default=[], metavar="K=V",
                       help="a build parameter of an operator unit or a study module (its "
                            "headers rendered at that point; recorded in the manifest)")
        q.add_argument("--json", action="store_true", help="print the manifest")

    q = s.add_parser("rtl", help="the RTL closure: files in compile order, headers, "
                     "licences, manifest with sha256, ports.json")
    common(q)
    q.add_argument("--inline", action="store_true",
                   help="inline every `include into the sources (for a packer without an "
                   "include path, such as tapa pack --custom-rtl)")
    q.add_argument("--no-check", action="store_true",
                   help="skip elaborating the exported files alone")
    wrap_args(q)
    q.set_defaults(func=cmd_rtl)

    q = s.add_parser("cmodel", help="the closure built by Verilator into a C++ model with "
                     "a small class and an example harness")
    common(q)
    q.add_argument("--no-build", action="store_true", help="write the sources, do not build")
    q.add_argument("--run-example", action="store_true",
                   help="run one golden call (two frames) of an operator unit through the "
                   "built model")
    q.add_argument("--cxx", metavar="COMPILER",
                   help="C++ compiler for the model (the foreign simulator's, so its C++ "
                   "runtime matches); default: Verilator's")
    q.add_argument("-j", "--jobs", type=int, help="compile jobs (default: up to 16)")
    wrap_args(q)
    q.set_defaults(func=cmd_cmodel)
    pack_args(s)


def pack_args(s: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    q = s.add_parser("pack", help="a TAPA kernel with our RTL in place of its custom-RTL "
                     "tasks: tapa pack on a fresh copy of the work directory, then the .xo "
                     "checked (docs/export.md)")
    q.add_argument("work", help="tapa compile's work directory (-w)")
    q.add_argument("--export", action="append", required=True, metavar="DIR",
                   help="an asp export rtl --wrap tapa --inline directory (one per RTL task)")
    q.add_argument("--out", metavar="XO", help="the .xo to write (not with --check-only)")
    q.add_argument("--extern", action="append", default=[], metavar="MODULE",
                   help="a module the kernel instantiates that the tool supplies (a vendor "
                        "primitive or IP): not reported as undefined")
    q.add_argument("--check-only", action="store_true",
                   help="the checks before tapa pack only (every instantiated module "
                        "defined, ports, scalars, exports), no pack: right after tapa compile")
    q.add_argument("--keep-work", action="store_true",
                   help="keep the fresh work copy and the staged RTL beside the .xo")
    q.add_argument("--json", action="store_true", help="print the report")
    q.set_defaults(func=cmd_pack)


def wrap_args(q: argparse.ArgumentParser) -> None:
    q.add_argument("--wrap", choices=("tapa",),
                   help="also write the top a framework needs around the unit: tapa, the "
                   "custom RTL of a TAPA task (FIFOs, ap_ctrl_hs, scalars; docs/export.md)")
    q.add_argument("--task", metavar="NAME", help="--wrap: the task's module name "
                   "(default <unit>_tapa)")
    q.add_argument("--stream", action="append", default=[], metavar="LABEL=NAME",
                   help="--wrap: the FIFO argument name of one of the unit's streams "
                   "(in, out, req, rsp; default the label)")
    g = q.add_mutually_exclusive_group()
    g.add_argument("--detached", action="store_true",
                   help="--wrap tapa: a free-running unit with no start/done, invoked "
                   "detached (tapa::detach): no call state, scalars not latched")
    g.add_argument("--call", choices=("frames",),
                   help="--wrap tapa: a free-running unit called for cfg_frames output "
                   "frames (start; done after the last frame's last word)")


def _wrap(args: argparse.Namespace) -> dict:
    if (args.task or args.stream or args.detached or args.call) and not args.wrap:
        raise ValueError("--task, --stream, --detached and --call go with --wrap")
    names = {}
    for item in args.stream:
        label, sep, name = item.partition("=")
        if not sep or not label or not name:
            raise ValueError(f"--stream {item!r}: write LABEL=NAME")
        names[label] = name
    mode = "detached" if args.detached else "frames" if args.call == "frames" else "call"
    return {"wrap": args.wrap, "task": args.task, "stream_names": names, "wrap_mode": mode}


def _out_path(args: argparse.Namespace, path: str) -> Path:
    """A path the caller gave, from the caller's working directory (``asp -C DIR`` changes
    the process's, not the caller's)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(getattr(args, "caller_cwd", ".")) / p


def _params(args: argparse.Namespace) -> dict:
    from agentsparse.study import parse_sets

    return parse_sets(args.set) if args.set else {}


def _guard(func):  # noqa: ANN001, ANN202
    def run(args: argparse.Namespace) -> int:
        from .rtl import ExportError, ExportUsage

        try:
            return int(func(args))
        except (ExportError, ValueError, FileNotFoundError, KeyError) as exc:
            print(f"asp export: {exc}", file=sys.stderr)
            usage = isinstance(exc, ExportUsage | KeyError | ValueError | FileNotFoundError)
            return exits.USAGE if usage else exits.FAILED
    return run


def _files_summary(m: dict) -> str:
    roles: dict[str, int] = {}
    for f in m["files"]:
        roles[f["role"]] = roles.get(f["role"], 0) + 1
    return ", ".join(f"{n} {r}{'s' if n > 1 else ''}" for r, n in roles.items())


@_guard
def cmd_rtl(args: argparse.Namespace) -> int:
    from .rtl import export_rtl

    args.out = str(_out_path(args, args.out))
    m = export_rtl(args.unit, args.out, root=args.study, inline_includes=args.inline,
                   params=_params(args), check=not args.no_check, **_wrap(args))
    if args.json:
        print(json.dumps(m, indent=1, default=str))
    else:
        out = Path(args.out)
        print(f"{m['top']} ({m['kind']}): {_files_summary(m)} in {out}")
        print(f"  compile order {out / 'files.txt'}, {out / 'filelist.f'}; ports "
              f"{out / 'ports.json'}; manifest {out / 'manifest.json'}")
        lic = sorted({f["licence"] for f in m["files"]})
        print(f"  licences {', '.join(lic)}" + (f"; vendored licence files in "
                                                 f"{out / 'LICENSES'}" if m["licences"] else ""))
        for u in m["unresolved_includes"]:
            print(f"  note: `include \"{u}\" not found on disk, left as written")
        w = m.get("wrap")
        if w:
            print(f"  wrapped: {w['top']} ({w['kind']}) in {out / w['file']}; word layout "
                  f"{out / w['layout']}, {out / w['words_header']}"
                  + (f"; unit outputs left open: {', '.join(w['unconnected_outputs'])}"
                     if w["unconnected_outputs"] else ""))
        for d in m["data_reads"]:
            print(f"  note: {d['source']} reads {d.get('name') or d.get('parameter')} with "
                  f"$readmem ({d.get('path') or 'not found'})")
        chk = m["check"]
        if chk.get("ran"):
            print("  check: the exported files elaborate alone (Verilator)" if chk["ok"] else
                  f"  CHECK FAILED: {chk.get('error')}")
    if m["check"].get("ran") and not m["check"]["ok"]:
        return exits.FAILED
    return exits.OK


@_guard
def cmd_cmodel(args: argparse.Namespace) -> int:
    from .cmodel import export_cmodel

    args.out = str(_out_path(args, args.out))
    m = export_cmodel(args.unit, args.out, root=args.study, params=_params(args),
                      build_model=not args.no_build, example=args.run_example,
                      jobs=args.jobs, cxx=args.cxx, **_wrap(args))
    cm = m["cmodel"]
    if args.json:
        print(json.dumps(m, indent=1, default=str))
    else:
        out = Path(args.out)
        print(f"{m['top']} ({m['kind']}): C++ model in {out / 'cmodel'} (class "
              f"{cm['class']}, clock {cm['clock']}, reset {cm['reset']}); example "
              f"{cm['example_kind']}")
        b = cm.get("build")
        if b:
            print(f"  build: {'ok' if b['ok'] else 'FAILED'} in {b['seconds']} s "
                  f"({b.get('compiler')}); link {' '.join(b['link'])}"
                  + ("" if b["ok"] else f"\n  {b.get('error')}"))
        run = cm.get("example_run")
        if run:
            print(f"  example: {run.get('output') or run.get('skipped')}")
    b = cm.get("build")
    if b and not b["ok"]:
        return exits.FAILED
    run = cm.get("example_run")
    if run and not run.get("skipped") and not run.get("equal"):
        return exits.FAILED
    return exits.OK


@_guard
def cmd_pack(args: argparse.Namespace) -> int:
    from .tapapack import pack

    rep = pack(_out_path(args, args.work), [_out_path(args, e) for e in args.export],
               _out_path(args, args.out) if args.out else None, keep=args.keep_work,
               extern=args.extern,
               check_only=args.check_only)
    if args.check_only:
        print(f"checked {rep['work']}: every module instantiated defined, "
              f"{len(rep['tasks'])} task(s) staged; not packed (--check-only)")
        return exits.OK
    if args.json:
        print(json.dumps(rep, indent=1, default=str))
    else:
        for t in rep["tasks"]:
            print(f"{t['task']}: {t['form']}, {t['files']} files from {t['export']}"
                  + (f"; removed {', '.join(t['removed'])}" if t.get("removed") else ""))
        print(f"packed {rep['xo']} in {rep['pack']['seconds']} s; checked: every exported "
              "file in it byte for byte, each task's module once, no placeholder RTL left")
    return exits.OK
