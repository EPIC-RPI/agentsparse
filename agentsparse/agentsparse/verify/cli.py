"""Subcommands ``gls``, ``mutate``, ``equiv``, ``prove`` (contract ``study.md``)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from agentsparse import exits
from agentsparse import study as study_mod
from agentsparse.flow.records import add_label_args, apply_label_args


def say(*args: object) -> None:
    """A progress line, flushed: a run whose output goes to a file or a pipe shows each
    line as it happens (2026-11-27: ``asp mutate > log`` stayed empty until it ended)."""
    print(*args, flush=True)


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("gls", help="simulate the synthesized netlist on the regression's vectors")
    _point_args(p)
    p.add_argument("--synth", choices=("auto", "vivado", "yosys"), default="auto",
                   help="netlist producer (auto: vivado when present, else yosys)")
    p.add_argument("--clock", default="clk", help="clock port of the top (default clk)")
    p.add_argument("--reset", default="rst_n", help="active-low reset port; outputs are "
                   "compared from the cycle after its first asserted edge (default rst_n)")
    p.set_defaults(func=cmd_gls)

    p = sub.add_parser("mutate", help="mutation-test the testbenches")
    _point_args(p)
    p.add_argument("--max", type=int, default=40, metavar="N",
                   help="mutants to run, sampled from the seed (default 40; 0 = all)")
    p.add_argument("--seed", type=int, default=1, help="sampling seed (default 1)")
    p.add_argument("-j", "--jobs", type=int, default=8, help="mutants run in parallel")
    p.add_argument("--module", help="mutate only hw/rtl/<MODULE>.sv")
    p.add_argument("--ops", help="comma-separated operator classes (default all: "
                   "rel,eq,logic,bit,arith,const,cond,stuck,swap,unary)")
    p.add_argument("--list", action="store_true", help="print the mutants, run nothing")
    p.add_argument("--all-benches", action="store_true",
                   help="run every testbench on each mutant (default: the benches of the "
                   "modules that instantiate the mutated file, the only ones that can see it)")
    p.add_argument("--timeout", type=int, metavar="S",
                   help="wall-clock limit of one mutant's testbench run (default five times "
                   "the unmutated run, at least 60 s); a mutant still running then is "
                   "killed and counts as killed by timeout")
    p.set_defaults(func=cmd_mutate)

    p = sub.add_parser("equiv", help="exhaustive check of a combinational module "
                       "against its golden function; --against REV: the module now against "
                       "itself at a git revision (--seq: every cycle after reset)")
    _point_args(p)
    p.add_argument("module", help="module name (hw/rtl/<module>.sv)")
    p.add_argument("--golden", metavar="FILE::FUNCTION",
                   help="golden function (default: the module's Golden: header tag)")
    p.add_argument("--max-bits", type=int, default=20,
                   help="largest total input width checked (default 20)")
    p.add_argument("--against", metavar="REV",
                   help="compare with the module at this git revision of the study (a "
                   "miter proven by asp prove's engines) instead of the golden function")
    p.add_argument("--seq", action="store_true",
                   help="with --against: a sequential module, outputs equal in every cycle "
                   "after reset (pdr, bounded fallback, an honest unknown)")
    p.add_argument("--no-props", action="store_true",
                   help="with --against: leave out hw/fv/<module>_props.sv (its assumptions "
                   "constrain the inputs to what the environment does)")
    p.add_argument("--every-cycle", action="store_true",
                   help="with --against: compare a stream's payload in every cycle, not "
                   "only while its valid is high")
    p.add_argument("--init", choices=("free", "zero"), default="free",
                   help="with --against: registers without reset start free and independent "
                   "(default) or at 0 in both copies")
    p.add_argument("--depth", type=int, metavar="N", help="with --against: bounded cycles")
    p.add_argument("--timeout", type=int, metavar="S", help="with --against: s per task")
    p.add_argument("--engine", choices=("pdr", "smtbmc", "portfolio"),
                   help="with --against: the prover (default pdr)")
    p.set_defaults(func=cmd_equiv)

    p = sub.add_parser("prove", help="prove a module's properties (hw/fv/<module>_props.sv) "
                       "with SymbiYosys: proven, counterexample or unknown")
    p.add_argument("module", nargs="?", help="only this module's property file")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="override one parameter for this run (also ASP_PARAMS)")
    p.add_argument("--library", action="store_true",
                   help="the harness library's property files (harness/lib/fv), not a "
                   "study's; written under ./build/prove-library")
    p.add_argument("--harness", metavar="NAME",
                   help="a harness's own property files (harness/NAME/fv: operator, the "
                   "call sequencer's modules); written under ./build/prove-NAME")
    p.add_argument("--depth", type=int, metavar="N",
                   help="cycles of the bounded check and of k-induction (default: the "
                   "file's '// prove: depth=N', study.toml [prove] depth, else 20)")
    p.add_argument("--cover-depth", type=int, metavar="N",
                   help="cycles the cover task searches (default: the depth)")
    p.add_argument("--timeout", type=int, metavar="S",
                   help="seconds for each sby task (default: the file's or study.toml "
                   "[prove] timeout, else 300)")
    p.add_argument("--engine", choices=sorted(prove_engines()),
                   help="pdr (abc pdr, default), smtbmc (k-induction with z3, word level) or "
                   "portfolio (both at once, first verdict wins)")
    p.add_argument("--clock", metavar="PORT", help="clock port (default clk)")
    p.add_argument("--reset", metavar="PORT",
                   help="active-low reset port (default rst_n; !rst for an active-high one)")
    p.add_argument("-j", "--jobs", type=int, metavar="N",
                   help="proofs run at once (default study.toml [prove] jobs, else 1)")
    p.add_argument("--no-record", action="store_true",
                   help="do not append formal records (a study's proofs record by default)")
    p.add_argument("--init", action="store_true",
                   help="write hw/fv/<module>_props.sv from the module's ports (a checker "
                   "per stream), or with --update rewrite an existing file's port list "
                   "and bind line after a port change, keeping its properties")
    p.add_argument("--update", action="store_true", help="with --init: rewrite the ports")
    p.add_argument("--json", action="store_true", help="print the structured result")
    exits.add_strict(p)
    add_label_args(p)
    p.set_defaults(func=cmd_prove)


def _point_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="override one parameter for this run (also ASP_PARAMS)")
    p.add_argument("--no-record", action="store_true", help="do not append records")
    p.add_argument("--json", action="store_true", help="print the structured result")
    exits.add_strict(p)
    add_label_args(p)


def _emit(args: argparse.Namespace, result: dict[str, Any]) -> int:
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif not result.get("ok") and result.get("error"):
        print(f"asp {args.command}: {'SKIPPED' if result.get('skipped') else 'FAILED'}: "
              f"{result['error']}")
        if result.get("log_tail"):
            print("     " + "\n     ".join(str(result["log_tail"]).splitlines()[-15:]))
    if result.get("skipped"):  # a tool it needs is absent: nothing was checked, exit 3
        return exits.code(True, True, args.strict)
    return 0 if result.get("ok") else 1


def cmd_gls(args: argparse.Namespace) -> int:
    apply_label_args(args)
    from . import gls

    try:
        point = _role_point(args)
        result = gls.run(overrides=point.overrides, synth=args.synth,
                         clock=args.clock, reset=args.reset, record=not args.no_record,
                         echo=None if args.json else say, as_point=point)
    except (ValueError, study_mod.StudyError) as exc:
        print(f"asp gls: {exc}")
        return 2
    return _emit(args, result)


def cmd_mutate(args: argparse.Namespace) -> int:
    apply_label_args(args)
    from . import mutate

    ops = tuple(o.strip() for o in args.ops.split(",")) if args.ops else mutate.OPERATORS
    unknown = sorted(set(ops) - set(mutate.OPERATORS))
    if unknown:
        print(f"asp mutate: unknown operator classes {unknown}; known {mutate.OPERATORS}")
        return 2
    try:
        if args.list:
            st = study_mod.load()
            pop = mutate.population(st.root, args.module, ops)
            for m in mutate.sample(pop, args.max or None, args.seed):
                print(f"{m.id} {m.describe()}")
            print(f"{len(pop)} mutants")
            return 0
        point = _role_point(args)
        result = mutate.run(overrides=point.overrides, as_point=point,
                            max_mutants=args.max or None, seed=args.seed, jobs=args.jobs,
                            module=args.module, ops=ops, record=not args.no_record,
                            echo=None if args.json else say, timeout=args.timeout,
                            all_benches=args.all_benches)
    except (ValueError, study_mod.StudyError) as exc:
        print(f"asp mutate: {exc}")
        return 2
    return _emit(args, result)


def cmd_equiv(args: argparse.Namespace) -> int:
    apply_label_args(args)
    from . import equiv

    if args.against:
        return _equiv_against(args)
    if args.seq:
        print("asp equiv: --seq compares two revisions; give --against REV")
        return 2
    try:
        point = _role_point(args)
        result = equiv.run(module=args.module, golden=args.golden,
                           overrides=point.overrides, max_bits=args.max_bits,
                           record=not args.no_record, echo=None if args.json else say,
                           as_point=point)
    except (ValueError, study_mod.StudyError) as exc:
        print(f"asp equiv: {exc}")
        return 2
    return _emit(args, result)


def prove_engines() -> list[str]:
    from .prove import ENGINES

    return list(ENGINES)


def cmd_prove(args: argparse.Namespace) -> int:
    """Exit 0 when every proof is proven, 1 on a counterexample or an error, 3 when a
    proof ended without a verdict, no property file applies or a tool is absent."""
    from . import prove

    if args.init:
        return _prove_init(args)
    apply_label_args(args)
    try:
        recorder = None
        harness = getattr(args, "harness", None)
        overrides = study_mod.parse_sets(args.set)
        point = None
        if not args.library and not harness:
            point = _role_point(args)
            overrides = point.overrides
        if point is not None and not args.no_record:
            recorder = _recorder(overrides, point)
        result = prove.run(module=args.module, overrides=overrides,
                           library=args.library, harness=harness, depth=args.depth,
                           timeout=args.timeout,
                           cover_depth=args.cover_depth, engine=args.engine,
                           clock=args.clock, reset=args.reset, jobs=args.jobs,
                           echo=None if args.json else say, recorder=recorder)
    except (ValueError, study_mod.StudyError) as exc:
        print(f"asp prove: {exc}")
        return 2
    if recorder is not None and recorder.written:
        warn = recorder.dirty_warning()
        if warn and not args.json:
            print(warn)
        where = prove.linked_worktree_note(recorder.root)  # say where it went
        if where and not args.json:
            print(where)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif result.get("skipped") or result.get("error"):
        print(f"asp prove: {'SKIPPED' if result.get('skipped') else 'FAILED'}: "
              f"{result['error']}")
    if not result.get("ok"):
        return exits.FAILED
    return exits.code(True, bool(result.get("skipped") or result.get("unknown")),
                      args.strict)


def _recorder(overrides: dict[str, Any], point: Any = None) -> Any:
    """The recorder of a study's proofs: the point's parameters, the command's labels;
    with ``--role baseline``, the candidate's parameters (:func:`_role_point`)."""
    from agentsparse.flow import params
    from agentsparse.flow.records import Recorder, recorder_kw

    st = study_mod.load()
    return Recorder(st.root, params.effective(st.root, overrides), **recorder_kw(point))


def _role_point(args: argparse.Namespace) -> Any:
    """The point this command runs at for its role: ``--role baseline`` runs the study's
    ``[baseline]`` point and records with the candidate's parameters, as ``asp regress``
    and ``asp asic`` do (:func:`agentsparse.flow.records.role_point`)."""
    from agentsparse.flow.records import role_point

    try:
        point = role_point(None, study_mod.parse_sets(args.set))
    except ValueError as exc:  # a label or a [baseline] value the study does not define
        raise study_mod.StudyError(str(exc)) from exc
    if point.as_params and not getattr(args, "json", False):
        say(point.as_note)
    return point


def _prove_init(args: argparse.Namespace) -> int:
    from . import propgen

    if not args.module:
        print("asp prove --init: name the module (asp prove --init MODULE)")
        return 2
    try:
        out = propgen.write(module=args.module, update=args.update,
                            overrides=study_mod.parse_sets(args.set))
    except (ValueError, OSError, study_mod.StudyError) as exc:
        print(f"asp prove --init: {exc}")
        return 2
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print(out["message"])
    return 0


def _equiv_against(args: argparse.Namespace) -> int:
    from . import seqequiv

    try:
        result = seqequiv.run(module=args.module, against=args.against, seq=args.seq,
                              overrides=study_mod.parse_sets(args.set),
                              props=not args.no_props, depth=args.depth,
                              every_cycle=args.every_cycle, init=args.init,
                              timeout=args.timeout, engine=args.engine,
                              record=not args.no_record, echo=None if args.json else say)
    except (ValueError, study_mod.StudyError) as exc:
        print(f"asp equiv: {exc}")
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif result.get("error"):
        print(f"asp equiv: {'SKIPPED' if result.get('skipped') else 'FAILED'}: "
              f"{result['error']}")
    if result.get("skipped") or result.get("unknown"):
        return exits.code(True, True, args.strict)
    return 0 if result.get("ok") else 1
