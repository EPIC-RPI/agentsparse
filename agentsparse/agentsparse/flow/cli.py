"""Subcommands ``check``, ``new``, ``regress``, ``sweep``, ``synth`` (contract ``study.md``),
and the inner debug loop: ``sim`` (one bench), ``trace`` (a waveform as a table),
``synth explain`` (the last synthesis's paths and area)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentsparse import exits
from agentsparse import study as study_mod
from agentsparse.hwtools.slots import SlotError

from . import regress, rtl
from .records import LabelError, add_label_args, apply_label_args


def say(*args: object) -> None:
    """A progress line, flushed: a run whose output goes to a file or a pipe shows each
    line as it happens (2026-11-27: ``asp mutate > log`` stayed empty until it ended)."""
    print(*args, flush=True)


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("check", help="tool availability and versions on this host")
    p.add_argument("--json", action="store_true", help="print the structured report")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("depends", help="files taken from another study, pinned "
                       "(study.toml [[depends]]): check the pins, or print a new one")
    dsub = p.add_subparsers(dest="action", metavar="<check|pin>")
    d = dsub.add_parser("check", help="each pin against the vendored copies and the other "
                        "study's commit (never its working tree)")
    d.set_defaults(func=cmd_depends_check)
    d = dsub.add_parser("pin", help="print the [[depends]] block for files of another study "
                        "at a commit (writes nothing)")
    d.add_argument("name")
    d.add_argument("path", help="the other study's checkout, relative to this study")
    d.add_argument("commit")
    d.add_argument("files", nargs="+", metavar="FILE")
    d.set_defaults(func=cmd_depends_pin)

    p = sub.add_parser("slots", help="host job slots: who holds them, who waits (`asp slots "
                       "run -- CMD` holds one around a command)")
    p.add_argument("--pool", choices=("vendor", "asic", "light"), default=None)
    p.add_argument("--json", action="store_true")
    ssub = p.add_subparsers(dest="slots_cmd", metavar="[run]")
    r = ssub.add_parser("run", help="hold slot(s) while a command runs (a vendor job started "
                        "outside asp: TAPA, a script of several steps)")
    r.add_argument("--pool", dest="run_pool", choices=("vendor", "asic", "light"),
                   default="vendor")
    r.add_argument("--slots", type=int, default=1, help="slots the job takes from the host "
                   "(all at once; at most the host's size)")
    r.add_argument("--procs", type=int, default=1, help="processes the job runs (e.g. 8 "
                   "for tapa -j 8; recorded in the holder line)")
    r.add_argument("--name", help="what the holder line calls the job")
    r.add_argument("--kind", choices=("link", "impl", "synth", "hls", "asic"),
                   help="the job's memory kind (default: guessed from the command; "
                   "site key slot_mem_gb gives the gigabytes per kind)")
    r.add_argument("--mem-gb", type=float, default=None,
                   help="the memory the job needs (GB; 0: none); the slot is granted only "
                   "when the host has it")
    r.add_argument("--keep-link", metavar="DIR",
                   help="a v++ link: keep its routed checkpoint and reports in DIR/_x after "
                   "a successful run and delete the rest of DIR/_x (adds --save-temps to a "
                   "v++ --link command; a script must pass it itself)")
    r.add_argument("--timeout", type=float, default=None, help="seconds (default two days)")
    r.add_argument("cmd", nargs=argparse.REMAINDER, help="-- COMMAND ARGS...")
    p.set_defaults(func=cmd_slots)

    p = sub.add_parser("new", help="create a study from the template skeleton")
    p.add_argument("dir", help="directory to create (its name is the default study name)")
    p.add_argument("--flavor", choices=study_mod.FLAVORS, required=True,
                   help="rtl, or hls (EXPERIMENTAL: docs/archived.md; needs Vitis HLS)")
    p.add_argument("--harness", default="none", help="harness name for study.toml")
    p.add_argument("--name", help="study name (default: the directory name)")
    p.add_argument("--visibility", choices=study_mod.VISIBILITIES, default="open")
    p.add_argument("--template", help="template checkout (default: site config 'template', else "
                   "agentsparse-hw-template beside the framework's checkout)")
    p.add_argument("--no-git", action="store_true", help="do not git init the new study")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("regress", help="the verdict: mirror, golden, lint, sim, synth "
                       "(and the ARCHIVED seam step, only for a study.toml [seam])")
    _point_args(p)
    p.add_argument("--through", metavar="TIER", help="stop after this step or tier "
                   "(mirror, golden, lint, sim_rtl|sim_c, prove, est_fpga (the yosys "
                   "estimate, no vendor tool; rtl), cosim (hls: Vitis co-simulation, "
                   "before any Vivado step; on the way to a later step only with "
                   "study.toml [cosim]), synth_fpga, route_fpga)")
    p.add_argument("--regen", action="store_true",
                   help="rewrite the committed generated header from model/config.py first")
    p.add_argument("--coverage", action="store_true",
                   help="sim_rtl with Verilator coverage: line, toggle, branch and cover "
                   "statements per module, from verilator_coverage (advisory, never a gate)")
    p.add_argument("--seeds", metavar="N|A-B|A,B",
                   help="sim_rtl: run every testbench on these random-start seeds (N: 1 to "
                   "N); a module passes when every seed does, its record names the seeds "
                   "that failed (default: one run at ASP_SEED, else 1)")
    p.add_argument("--keep-going", action="store_true",
                   help="sim_rtl: run every testbench and report every failing one (default: "
                   "stop at the first)")
    _timeout_arg(p)
    _baseline_args(p)
    _unit_arg(p)
    p.add_argument("--record-as", metavar="FILE", help=argparse.SUPPRESS)  # asp sweep
    p.set_defaults(func=cmd_regress)

    p = sub.add_parser("sweep", help="regress at every point of a grid; one table out")
    p.add_argument("--grid", action="append", required=True, metavar="NAME=V1,V2,...",
                   help="one parameter axis; repeat for a cross product")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="a parameter fixed at every point")
    p.add_argument("--through", metavar="TIER", help="as for regress")
    p.add_argument("-j", "--jobs", type=int, default=1, help="points run in parallel")
    p.add_argument("--json", action="store_true", help="print the structured result")
    exits.add_strict(p)
    add_label_args(p)
    _baseline_args(p)
    p.add_argument("--no-baseline", action="store_true",
                   help="do not run the baseline declared in study.toml [baseline]")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("synth", help="Vivado out-of-context synthesis (hls: of the generated "
                       "RTL in its wrapper, after csynth); "
                       "'asp synth explain': the last run's worst paths and area by module")
    p.add_argument("action", nargs="?", choices=("run", "explain"), default="run",
                   help="run (default): synthesize; explain: read the last run's reports "
                   "(50 worst paths grouped by instance and endpoint, logic vs route, "
                   "hierarchical LUT/FF/BRAM/DSP shares), no Vivado run")
    p.add_argument("--stage", choices=("synth", "impl"), default=None,
                   help="explain: which reports (default impl when the run has them)")
    p.add_argument("--from-link", metavar="DIR|DCP",
                   help="explain: a platform link's routed reports (a directory, searched "
                   "for the newest routed timing summary) or a checkpoint (.dcp, read by "
                   "Vivado in a host slot) instead of the out-of-context run")
    p.add_argument("--prefix", metavar="PATH",
                   help="explain: group the paths below this instance path (default: the "
                   "longest one every endpoint shares)")
    _point_args(p)
    p.add_argument("--impl", action="store_true", help="continue through place and route "
                   "(with the router's congestion: levels, first-pass overlaps, the windows "
                   "and the cells in them, recorded)")
    p.add_argument("--est", action="store_true", help="the yosys estimate alone (tier "
                   "est_fpga; rtl): no vendor tool runs, on any host")
    p.add_argument("--rev", metavar="REV",
                   help="synthesize this older revision (commit, tag, branch) of the study "
                   "from a checkout under build/rev/, without touching the working tree; "
                   "records go into this study's file with that commit as their source")
    p.add_argument("--fmax", action="store_true", help="binary-search the highest passing clock")
    p.add_argument("--shell-io", action="store_true",
                   help="time the unit's ports as the harness's shell drives them (operator: "
                   "inputs 1.5 ns after the clock edge, outputs 2.2 ns before it, measured "
                   "in a link); recorded with io_delay_ns. Out-of-context timing is still no "
                   "bound for a linked unit; with --impl the closest estimate before a link")
    p.add_argument("--io-delay", metavar="IN,OUT",
                   help="time the unit's ports with these delays in ns, for any harness: "
                   "inputs IN ns after the clock edge, outputs needed OUT ns before it "
                   "(default: study.toml [target] io_delay_ns, else ports untimed, said in "
                   "every record's note); recorded as params io_delay_ns and tools io_timing")
    _timeout_arg(p)
    _baseline_args(p)
    _unit_arg(p)
    p.set_defaults(func=cmd_synth)

    register_debug(sub)
    from . import fitcli  # asp fit: place and route in the region a link gives the kernel

    fitcli.register(sub)


def _point_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="override one parameter for this run (also ASP_PARAMS)")
    p.add_argument("--no-record", action="store_true", help="do not append records")
    p.add_argument("--json", action="store_true", help="print the structured result")
    exits.add_strict(p)
    add_label_args(p)


def _timeout_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--timeout-min", type=float, metavar="MIN",
                   help="one Vivado run's wall-clock limit in minutes (default: "
                   "ASP_VIVADO_TIMEOUT seconds, site key vivado_timeout_s, else 60 for "
                   "synthesis and 180 through place and route); time waiting for a host "
                   "slot never counts")


def _baseline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--baseline-set", action="append", metavar="NAME=VALUE",
                   help="the baseline is this unit with NAME=VALUE (repeat; replaces "
                   "study.toml [baseline] params; VALUE @OTHER takes parameter OTHER's value)")


def _unit_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--unit", metavar="TOP",
                   help="a study with several units (study.toml [study] units): the unit "
                   "to synthesize and the modules whose testbenches run (default: [study] "
                   "top)")


def _baseline_set(args: argparse.Namespace) -> dict[str, Any] | None:
    pairs = getattr(args, "baseline_set", None)
    if not pairs:
        return None
    return study_mod.parse_sets(pairs)


def _emit(args: argparse.Namespace, result: dict[str, Any]) -> int:
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    # PASSED WITH GAPS (a step skipped, estimated or partial for a missing tool): exit 3
    return exits.code(bool(result.get("ok")), bool(result.get("gaps")),
                      getattr(args, "strict", False))


def _slot_message(exc: Exception) -> str:
    msg = " ".join(str(exc).splitlines()).strip()
    head = msg.split(". In a test:", 1)[0]
    return head + ("." if head != msg and not head.endswith(".") else "")


def _run(args: argparse.Namespace, **kw: Any) -> int:
    try:
        apply_label_args(args)
        record_as = None
        if getattr(args, "record_as", None):
            record_as = json.loads(Path(args.record_as).read_text())
        if getattr(args, "rev", None):
            from . import rev

            here = study_mod.load().root
            kw["root"], short = rev.checkout(here, args.rev)
            kw.update(records_to=here, where_note=rev.note(args.rev, short, kw["root"], here))
            print(f"asp synth --rev {args.rev}: commit {short}, checkout {kw['root']}")
        if getattr(args, "timeout_min", None):
            kw["timeout_s"] = args.timeout_min * 60
        run = regress.Run(overrides=study_mod.parse_sets(args.set), record=not args.no_record,
                          echo=None if args.json else say, baseline_set=_baseline_set(args),
                          record_as=record_as, unit=getattr(args, "unit", None), **kw)
    except (regress.FlowError, study_mod.StudyError, LabelError, OSError, ValueError) as exc:
        print(f"asp: {exc}")  # flow.rev.RevError is a ValueError
        return 2
    # Only a slot refusal becomes a one-line message here; any other error raised while the
    # flow runs keeps its traceback, as before.
    try:
        result = run.run()
    except SlotError as exc:
        print(f"asp: {_slot_message(exc)}")
        return 2
    return _emit(args, result)


def cmd_regress(args: argparse.Namespace) -> int:
    return _run(args, through=args.through, regen=args.regen, coverage=args.coverage,
                seeds=args.seeds, keep_going=args.keep_going)


def cmd_synth(args: argparse.Namespace) -> int:
    if args.action == "explain" and args.from_link:
        return cmd_synth_explain(args)
    try:
        flavor = study_mod.load().flavor
    except study_mod.StudyError as exc:
        print(f"asp: {exc}")
        return 2
    if args.action == "explain":
        return cmd_synth_explain(args)
    est = getattr(args, "est", False)
    io_delay = None
    if getattr(args, "io_delay", None):
        try:
            io_delay = rtl.parse_io_delay(args.io_delay)
        except ValueError as exc:
            print(f"asp: {exc}")
            return 2
    if est and (args.impl or args.fmax or flavor == "hls"):
        print("asp synth --est: the yosys estimate alone, an rtl study's (not with --impl "
              "or --fmax)")
        return 2
    if flavor == "hls":
        # the same synth_fpga as asp regress: Vitis (C simulation and csynth, whose estimate
        # is its own est_hls record), the generated RTL exported, then Vivado out of context
        # on it in its wrapper (hw/rtl/<top>.sv)
        return _run(args, through="route_fpga" if args.impl else "synth_fpga",
                    only=["mirror", "sim_c", "hls", "synth_fpga", "route_fpga"],
                    fmax=args.fmax, shell_io=args.shell_io, io_delay_ns=io_delay)
    return _run(args, through="route_fpga" if args.impl else "est_fpga" if est
                else "synth_fpga",
                only=["mirror", "synth_fpga", "route_fpga"], fmax=args.fmax,
                shell_io=args.shell_io, io_delay_ns=io_delay)


def cmd_sweep(args: argparse.Namespace) -> int:
    from . import sweep

    try:
        grid = sweep.parse_grid(args.grid)
        fixed = study_mod.parse_sets(args.set)
        st = study_mod.load()
        regress.through_step(st.flavor, args.through)
        bset = _baseline_set(args)
        baseline = {} if args.no_baseline else (bset if bset is not None
                                                 else st.baseline_params)
        result = sweep.run(st.root, grid, fixed=fixed, through=args.through, jobs=args.jobs,
                           echo=None if args.json else say, baseline=baseline,
                           role=args.role, variant=args.variant,
                           baseline_variant=st.baseline.get("variant"))
    except SlotError as exc:
        print(f"asp: {_slot_message(exc)}")
        return 2
    except (ValueError, study_mod.StudyError) as exc:
        print(f"asp: {exc}")
        return 2
    return _emit(args, result)


def _gb(v: object) -> str:
    return f"{v:g} GB" if isinstance(v, (int, float)) else f"? ({v})"


def cmd_slots(args: argparse.Namespace) -> int:
    from agentsparse.hwtools import slots

    if getattr(args, "slots_cmd", None) == "run":
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not cmd:
            print("asp slots run: give the command after --")
            return 2
        keep = None
        if args.keep_link:
            from agentsparse.hwtools import linkkeep

            cmd, note = linkkeep.with_save_temps(cmd)
            if note:
                print(f"asp slots run: {note}")
            keep = args.keep_link
        kind = args.kind or (slots.job_kind(" ".join(Path(c).name for c in cmd[:2]),
                                            args.run_pool))
        try:
            rc = slots.run_command(cmd, pool=args.run_pool, slots=args.slots,
                                   procs=args.procs, name=args.name, timeout=args.timeout,
                                   kind=kind, mem_gb=args.mem_gb)
        except SlotError as exc:
            print(f"asp slots run: {exc}")
            return 3
        if keep is not None:
            from agentsparse.hwtools import linkkeep

            if rc == 0:
                print("asp slots run: " + linkkeep.summary(linkkeep.prune(keep)))
            else:
                print(f"asp slots run: the command failed (exit {rc}): {keep}/_x kept whole")
        return rc
    st = slots.status(args.pool)
    if args.json:
        print(json.dumps(st, indent=1))
        return 0
    print(f"slot directory {st['dir']}")
    m = st.get("memory") or {}
    if m.get("total_gb"):
        print(f"memory: {m['available_gb']:g} of {m['total_gb']:g} GB available, "
              f"{m['owed_gb']:g} GB still owed to holders; a slot is granted when the rest "
              f"covers the job's need and a margin of {_gb(m.get('margin_gb'))} for jobs "
              "outside the slots (site slot_mem_margin_gb, 0 turns it off; need in GB by "
              "kind: "
              + ", ".join(f"{k} {v:g}" for k, v in m["per_kind_gb"].items()) + ")")
        for h in m.get("holders") or []:
            print(f"  pid {h.get('pid')}: {h.get('kind')}, declared {h.get('mem_gb'):g} GB, "
                  f"uses {h.get('rss'):.1f} GB, still owed {h.get('owed'):.1f} GB")
    for name, s in st["pools"].items():
        print(f"{name}: {s['size']} slots, {s['free']} free, {len(s['queue'])} waiting")
        for h in s["held"]:
            print(f"  held: {h}")
        for i, w in enumerate(s["queue"], 1):
            print(f"  queue {i}: {w}")
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    from . import new

    try:
        out = new.create(args.dir, flavor=args.flavor, harness=args.harness, name=args.name,
                         visibility=args.visibility, template=args.template,
                         git=not args.no_git)
    except new.NewError as exc:
        print(f"asp new: {exc}")
        return 2
    print(f"created {out['dir']} ({out['flavor']}, top {out['top']}) from {out['template']}"
          f" @ {out['template_commit'] or 'uncommitted'}"
          + (f" ({out['template_from']}: no --template, no site 'template')"
             if out.get("template_from") == "the checkout beside the framework" else ""))
    # `asp next` reads the new study's state and names the first step (the brief).
    print(f"next: cd {out['dir']} && asp next")
    return 0


def cmd_depends_check(args: argparse.Namespace) -> int:
    """``asp depends check``: exit 1 on a mismatch, 3 when a pin is not verified."""
    from . import depends

    try:
        st = study_mod.load()
        found = depends.check(st.root, depends.declared(st.raw))
    except (study_mod.StudyError, depends.DependsError) as exc:
        print(f"asp depends: {exc}")
        return 2
    if not found:
        print("asp depends: the study declares no [[depends]]")
        return 0
    for f in found:
        print(f"{f.kind.upper():9s} {f.text}")
    kinds = {f.kind for f in found}
    return exits.FAILED if "mismatch" in kinds else exits.GAPS if "gap" in kinds else exits.OK


def cmd_depends_pin(args: argparse.Namespace) -> int:
    from . import depends

    try:
        root = study_mod.find_root()
        # a re-pin keeps what each file is for (its copy, a layout file's unit and forms)
        try:
            was = [d for d in depends.declared(study_mod.load(root).raw)
                   if d.name == args.name]
        except (study_mod.StudyError, depends.DependsError):
            was = []
        keep = {f.path: f for d in was for f in d.files}
        print(depends.pin_block(root, args.name, args.path, args.commit, args.files, keep))
    except (study_mod.StudyError, depends.DependsError) as exc:
        print(f"asp depends: {exc}")
        return 2
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from . import check

    report = check.run()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(check.render(report))
    return 0


def cmd_synth_explain(args: argparse.Namespace) -> int:
    from . import explain

    if args.from_link:
        try:
            src = Path(args.from_link)
            try:
                out_dir = study_mod.load().build_dir / "explain-link" / src.stem
            except study_mod.StudyError:
                out_dir = Path.cwd() / "build" / "explain-link" / src.stem
            e = explain.from_link(src, out_dir, prefix=args.prefix)
        except (FileNotFoundError, ValueError) as exc:
            print(f"asp synth explain: {exc}")
            return 2
        if args.json:
            print(json.dumps(e, indent=2, default=str))
        else:
            print("\n".join(explain.render(e)))
        return 0
    try:
        st = study_mod.load()
        if getattr(args, "rev", None):  # the reports of asp synth --rev REV
            from . import rev

            st = study_mod.load(rev.checkout(st.root, args.rev)[0])
        multi = len(regress.study_units(st)) > 1
        unit = getattr(args, "unit", None) or st.top
        work = explain.locate(st.root, study_mod.parse_sets(args.set), unit, multi)
        stage = args.stage or ("impl" if (work / "impl_timing_summary.rpt").is_file()
                               else "synth")
        e = explain.explain(work, stage=stage)
    except (FileNotFoundError, ValueError, study_mod.StudyError) as exc:
        print(f"asp synth explain: {exc}")
        return 2
    out = explain.write_json(e, work.parent / f"explain_{stage}.json")
    if args.json:
        print(json.dumps(e, indent=2, default=str))
    else:
        print("\n".join(explain.render(e)))
        print(f"(JSON: {out})")
    return 0


def register_debug(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("sim", help="one module's testbench, nothing else; no record "
                       "(asp regress is the verdict)")
    p.add_argument("module", help="the module whose tb/<module>/ bench runs")
    p.add_argument("--test", metavar="PATTERN",
                   help="only the tests whose name matches this regular expression "
                   "(cocotb's test filter; 'c11_|c12_' works)")
    p.add_argument("--trace-on-fail", action="store_true",
                   help="when a test fails, run the failing tests again with a VCD and "
                   "print the asp trace command for it")
    p.add_argument("--seed", type=int, help="the random initial state's seed (ASP_SEED)")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="override one parameter for this run (also ASP_PARAMS)")
    p.add_argument("--json", action="store_true", help="print the structured result")
    p.set_defaults(func=cmd_sim)

    p = sub.add_parser("trace", help="a waveform's signals around one cycle, as a table")
    p.add_argument("file", help="a VCD (asp sim --trace-on-fail, asp gls, asp prove)")
    p.add_argument("--around", default="end", metavar="CYCLE",
                   help="a cycle, 'end' (default: where a counterexample fails and a "
                   "cocotb test stopped), -N from the end, or a time with its unit (1250ns)")
    p.add_argument("--window", type=int, default=8, metavar="N",
                   help="cycles shown on each side (default 8)")
    p.add_argument("--signals", metavar="GLOB",
                   help="comma-separated globs on dotted paths below the scope "
                   "('*valid*,u_fifo.*'); default: the scope's own signals")
    p.add_argument("--scope", help="the scope to read (default: the first holding the clock)")
    p.add_argument("--clock", default="clk", help="clock signal (default clk)")
    p.add_argument("--json", action="store_true", help="print the table as JSON")
    p.set_defaults(func=cmd_trace)


def cmd_sim(args: argparse.Namespace) -> int:
    from . import sim

    try:
        r = sim.run(args.module, overrides=study_mod.parse_sets(args.set), test=args.test,
                    trace_on_fail=args.trace_on_fail, seed=args.seed,
                    echo=None if args.json else say)
    except (ValueError, OSError, study_mod.StudyError) as exc:
        print(f"asp sim: {exc}")
        return 2
    if args.json:
        print(json.dumps(r, indent=2, default=str))
    else:
        print("\n".join(sim.render(r)))
    if r.get("skipped"):
        return exits.GAPS
    return 0 if r.get("ok") else 1


def cmd_trace(args: argparse.Namespace) -> int:
    from . import trace

    try:
        t = trace.read(args.file, around=args.around, window=args.window,
                       signals=args.signals, scope=args.scope, clock=args.clock)
    except (trace.TraceError, OSError) as exc:
        print(f"asp trace: {exc}")
        return 2
    if args.json:
        print(json.dumps(t, indent=2))
    else:
        print("\n".join(trace.render(t)))
    return 0
