"""``asp kernel streams check|emit`` and ``asp kernel units`` (contract ``study.md``,
"``[kernel]``"; added 2026-11-27)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentsparse import exits
from agentsparse import study as study_mod


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("kernel", help="a kernel of several studies' units: its stream "
                       "layouts (check, emit headers) and its units at their pins")
    ksub = p.add_subparsers(dest="kernel_cmd", metavar="<streams|units>")
    s = ksub.add_parser("streams", help="the kernel's stream and word layouts")
    ssub = s.add_subparsers(dest="streams_cmd", metavar="<check|emit>")
    c = ssub.add_parser("check", help="validate the layout file ([kernel] streams, or FILE)")
    c.add_argument("file", nargs="?", help="a layout file (default: [kernel] streams)")
    c.add_argument("--set", action="append", default=[], metavar="NAME=V",
                   help="check at another value of a [layouts] params name")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_check)
    e = ssub.add_parser("emit", help="write the generated headers: in a unit study from its "
                        "[[depends]] pin of the layouts; in the kernel study for --unit into "
                        "--out")
    e.add_argument("--pin", metavar="NAME", help="the [[depends]] entry (unit study; default: "
                   "the one that pins a layout file)")
    e.add_argument("--unit", help="kernel study: the unit to generate for (default: all)")
    e.add_argument("--out", metavar="DIR", help="kernel study: the directory to write into")
    e.add_argument("--form", action="append", choices=("sv", "cpp", "py"),
                   help="kernel study: the forms (default: all three)")
    e.set_defaults(func=cmd_emit)
    u = ksub.add_parser("units", help="each unit: its study's pin, the health of that "
                        "study's evidence there, the layouts it was built against")
    u.add_argument("--json", action="store_true")
    u.set_defaults(func=cmd_units)


def _say(msg: str) -> None:
    print(msg, flush=True)


def cmd_check(args: argparse.Namespace) -> int:
    from . import emit, units
    from .streams import LayoutError, load

    st = None
    try:
        st = study_mod.load()
    except study_mod.StudyError:
        if not args.file:
            _say("asp kernel: not in a study, and no layout file given")
            return exits.USAGE
    rel = args.file
    k = None
    if st is not None:
        try:
            k = units.declared(st.raw)
        except units.KernelError as exc:
            _say(f"asp kernel: {exc}")
            return exits.FAILED
    if not rel:
        if k is None:
            _say("asp kernel: study.toml declares no [kernel] streams")
            return exits.USAGE
        rel = k.streams
    path = Path(rel) if Path(rel).is_absolute() or st is None else st.root / rel
    problems: list[str] = []
    lay = None
    try:
        at = {}
        for kv in args.set:
            name, _, v = kv.partition("=")
            try:
                at[name.strip()] = int(v, 0)
            except ValueError:
                _say(f"asp kernel: --set {kv}: NAME=integer")
                return exits.USAGE
        lay = load(path, rel, at)
        unknown = sorted(set(at) - set(lay.params))
        if unknown:
            problems.append("--set names no [layouts] params name: " + ", ".join(unknown))
        for unit in ["", *lay.units]:
            emit.constants(lay, emit.select(lay, unit))
    except LayoutError as exc:
        problems = list(exc.problems)
    if lay is not None and k is not None and not args.file:
        _, extra = units.report(st.root, st.raw)  # type: ignore[union-attr]
        problems += [p for p in extra if not p.startswith("layouts:")]
    if args.json:
        print(json.dumps({"file": rel, "ok": not problems, "problems": problems,
                          "sha256": lay.sha256 if lay else None}, indent=2))
    elif problems:
        _say(f"FAILED {rel}: {len(problems)} problem(s)")
        for p in problems:
            _say(f"  {p}")
    else:
        assert lay is not None
        n = sum(len(s.links()) for s in lay.streams)
        _say(f"OK     {rel}: {len(lay.units)} unit(s), {len(lay.enums)} enumeration(s), "
             f"{len(lay.formats)} format(s), {len(lay.streams)} stream entr(ies) ({n} "
             f"stream(s)); sha256 {lay.sha256}"
             + (" at " + ", ".join(f"{k}={v}" for k, v in lay.values.items()) if lay.values
                else ""))
    return exits.FAILED if problems else exits.OK


def cmd_emit(args: argparse.Namespace) -> int:
    from agentsparse.flow import depends

    from . import units
    from .streams import LayoutError

    try:
        st = study_mod.load()
        deps = depends.declared(st.raw)
        k = units.declared(st.raw)
    except (study_mod.StudyError, depends.DependsError, units.KernelError) as exc:
        _say(f"asp kernel: {exc}")
        return exits.USAGE
    try:
        if args.out or args.unit is not None and not args.pin:
            if k is None:
                _say("asp kernel: --unit/--out generate in the kernel study, which declares "
                     "[kernel] streams; this study declares none")
                return exits.USAGE
            return _emit_here(st, k, args)
        return _emit_pinned(st, deps, args)
    except LayoutError as exc:
        _say(f"asp kernel: the layouts do not check: {exc}")
        return exits.FAILED


def _emit_here(st: study_mod.Study, k, args: argparse.Namespace) -> int:
    from agentsparse.flow.depends import _git, digest

    from . import emit
    from .streams import load

    if not args.out:
        _say("asp kernel: --out DIR is required in the kernel study (a unit study takes its "
             "headers through its own pin)")
        return exits.USAGE
    lay = load(st.root / k.streams, k.streams)
    head = _git(st.root, "rev-parse", "HEAD")
    commit = head.stdout.decode().strip()[:12] if head.returncode == 0 else "uncommitted"
    at_head = _git(st.root, "show", f"HEAD:{k.streams}")
    if at_head.returncode != 0 or digest(at_head.stdout) != lay.sha256:
        commit += "+modified"  # the layout file differs from the commit
    out = Path(args.out)
    if not out.is_absolute():  # from where the caller stands, not the -C directory
        out = Path(getattr(args, "caller_cwd", None) or Path.cwd()) / out
    unit = args.unit or ""
    for form in args.form or emit.FORMS:
        target = out / Path(emit.rel_path(form, f"{lay.prefix.lower()}_streams")).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(emit.render(form, lay, unit, commit))
        _say(f"wrote {target}")
    return exits.OK


def _emit_pinned(st: study_mod.Study, deps, args: argparse.Namespace) -> int:
    from agentsparse.flow import depends

    from . import emit
    from .streams import loads

    pins = [(d, f) for d in deps for f in d.files if f.streams
            and (not args.pin or d.name == args.pin)]
    if not pins:
        _say("asp kernel: no [[depends]] entry pins a layout file (a file with streams = "
             "\"<unit>\")" + (f" under the name {args.pin}" if args.pin else ""))
        return exits.USAGE
    if len(pins) > 1:
        _say("asp kernel: several pins hold a layout file: name one with --pin ("
             + ", ".join(d.name for d, _ in pins) + ")")
        return exits.USAGE
    dep, f = pins[0]
    repo = depends.source(st.root, dep)
    data = depends.at_commit(repo, dep.commit, f.path) if repo is not None else None
    if data is None and f.copy and (st.root / f.copy).is_file():
        data = (st.root / f.copy).read_bytes()
    if data is None or depends.digest(data) != f.sha256:
        _say(f"asp kernel: {dep.name}: {f.path} at {dep.commit} is not here with its pinned "
             "sha256 (the other study is not on this host, lacks the commit, or the pin is "
             "wrong): nothing written")
        return exits.USAGE
    point = depends.study_params(st.root)  # names the headers may read, values to check at
    lay = loads(data, f.path, {k: v for k, v in point.items()
                               if isinstance(v, int) and not isinstance(v, bool)})
    for form in f.emit:
        rel = emit.rel_path(form, depends.stem(dep))
        target = st.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(emit.render(form, lay, f.streams, dep.commit, set(point)))
        read = sorted(n for n in lay.params if n in point)
        _say(f"wrote {rel} ({', '.join(f.streams)}, layouts {f.sha256[:12]} at "
             f"{dep.name}@{dep.commit}" + (f"; reads {', '.join(read)} from this study's "
                                           "parameters" if read else "") + ")")
    return exits.OK


def cmd_units(args: argparse.Namespace) -> int:
    from . import units

    try:
        st = study_mod.load()
    except study_mod.StudyError as exc:
        _say(f"asp kernel: {exc}")
        return exits.USAGE
    reps, problems = units.report(st.root, st.raw)
    if args.json:
        print(json.dumps({"units": [{
            "name": r.unit.name, "study": r.unit.study, "commit": r.commit or r.unit.commit,
            "produces": r.produces, "consumes": r.consumes, "after": r.after,
            "healthy": r.healthy if r.unit.study else None,
            "health": r.health.__dict__ if r.health else None,
            "layouts": r.layouts, "line": r.line()} for r in reps],
            "problems": problems}, indent=2))
    else:
        if not reps and not problems:
            _say("asp kernel: study.toml declares no [kernel]")
        for r in reps:
            _say(r.line())
            if r.produces or r.consumes:
                _say(f"    produces {', '.join(r.produces) or '-'}; consumes "
                     f"{', '.join(r.consumes) or '-'}")
        for p in problems:
            _say(f"PROBLEM {p}")
    if problems:
        return exits.FAILED
    return exits.GAPS if any(r.unit.study and r.repo is None for r in reps) else exits.OK
