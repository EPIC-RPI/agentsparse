"""``asp asic``: ASAP7 pre-layout synthesis, or OpenROAD post-route with ``--route``."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .. import exits
from .. import study as study_mod
from ..flow import records as flow_records
from . import activity as act_mod
from . import platform, run


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "asic", help="ASAP7: yosys + OpenSTA, or OpenROAD post-route with activity power",
        description="ASAP7 cost numbers for the study's unit (or explicit --sources). "
                    "Appends cost records (synth_asic, or route_asic with --route).")
    p.add_argument("action", nargs="?", choices=("cost", "explain", "pairs"), default="cost",
                   help="cost (default): run the flow; explain: map the worst paths of a "
                        "run back to the source; pairs: power records with their baseline, "
                        "or why none pairs")
    p.add_argument("--route", action="store_true", help="run OpenROAD through post-route STA")
    p.add_argument("--clk-mhz", type=float, help="target clock (default: study clk_mhz)")
    p.add_argument("--fmax", action="store_true", help="search the clock (re-implements)")
    p.add_argument("--fmax-iters", type=int, default=3)
    p.add_argument("--corner", default=platform.DEFAULT_CORNER,
                   help="tt, ss, ff, both (tt and ss), or a list")
    p.add_argument("--activity", metavar="SPEC",
                   help="power from simulated activity: a VCD/SAIF file (RTL annotation), "
                        "rtl, gate (simulate the routed netlist on the dump's port stimulus) "
                        "or rtl,gate; rtl and gate dump the study's testbench unless "
                        "--activity-from or --dump-activity DIR names the dump")
    p.add_argument("--activity-from", metavar="FILE",
                   help="the RTL dump that rtl/gate activity comes from")
    p.add_argument("--workload", metavar="NAME",
                   help="name of the vector set in the power records' workload "
                        "(default tb/<top> or file:<dump>)")
    p.add_argument("--blackbox", metavar="INST[,INST]",
                   help="cost with these instances (dotted paths) replaced by register stubs")
    p.add_argument("--force-macro-failure", action="store_true",
                   help="test hook: make the macro implementation fail for real, so the "
                        "estimated fallback records are produced")
    p.add_argument("--paths", metavar="FILE",
                   help="explain: a paths_<corner>_<pre|post>.json (default: the newest "
                        "under --workdir or the study's build directory)")
    p.add_argument("--group", default="all",
                   help="explain: reg2reg, in2reg, reg2out, in2out or all (default)")
    p.add_argument("--metric", default="power_dyn_w", help="pairs: the metric (power_dyn_w)")
    p.add_argument("--activity-scope", metavar="SCOPE",
                   help="dotted scope of the unit in the dump (default: the top name)")
    p.add_argument("--dump-activity", nargs="?", const=True, metavar="TB_DIR",
                   help="in a study: run the top's testbench through the flow's simulation "
                        "step with tracing and use its VCD; with TB_DIR: run that cocotb "
                        "Makefile directory instead")
    p.add_argument("--memory", choices=("macro", "flops", "stub"), default="macro",
                   help="asp_ram_sdp as FakeRAM macros (default), as flops, or as register "
                        "stubs (logic only); a macro implementation that fails falls back "
                        "to stubs plus the macros' abstract area, said in the record")
    p.add_argument("--utilization", type=float, default=40.0, help="core utilization, %%")
    p.add_argument("--set", action="append", metavar="K=V",
                   help="parameter override (a study: derived values recomputed by its "
                        "model/config.py; refused with --sources, see docs/asic.md)")
    p.add_argument("--sources", nargs="+", metavar="SV", help="explicit sources (no study)")
    p.add_argument("--top", help="top module (with --sources), or in a study a sub-module "
                                 "to cost on its own (a datapath without its buffers)")
    p.add_argument("--seed", type=int, help="detailed-route seed (ORFS OR_SEED)")
    p.add_argument("--include", action="append", default=[], metavar="DIR",
                   help="include directory, with --sources")
    p.add_argument("--clk-port", default="clk")
    p.add_argument("--unit", help="unit name for the records, with --sources")
    flow_records.add_label_args(p)  # --variant, --role: the same options as asp regress
    p.add_argument("--records", metavar="FILE",
                   help="append records here (default: the study's results/records.jsonl)")
    p.add_argument("--workdir", metavar="DIR", help="build directory (default: build/asic/...)")
    p.add_argument("-j", "--jobs", type=int, help="threads for OpenROAD stages")
    p.add_argument("--json", action="store_true", help="print the structured result")
    exits.add_strict(p)
    p.set_defaults(func=handler)


SET_WITH_SOURCES = (
    "--set is refused with --sources: without the study's model/config.py the derived "
    "parameters cannot be recomputed, and a textual header edit builds a different design "
    "(measured: N_IN=5632 with IDX_W left at 6 gave 18,402 um2 against 23,440 um2 for the "
    "real point). Run from the study (asp asic --set ...), or point --include at the header "
    "`asp regress --set ...` wrote (build/<point>/gen)")


def _target(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    overrides = study_mod.parse_sets(args.set)
    flow_records.apply_label_args(args)
    role, variant = flow_records.labels()
    meta: dict[str, Any] = {"variant": variant or "", "role": role}
    if args.sources:
        if overrides:
            raise study_mod.StudyError(SET_WITH_SOURCES)
        if not args.top:
            raise study_mod.StudyError("--sources needs --top")
        meta["unit"] = args.unit or args.top
        try:  # inside a study, the records go to it and carry its name and visibility
            st = study_mod.load()
            meta.update(study_name=st.name, visibility=st.visibility,
                        harness=st.harness.get("name", "none"), root=st.root)
        except study_mod.StudyError:
            pass
        return args.sources, {"top": args.top, "include_dirs": args.include,
                              "clk_port": args.clk_port, **meta}
    if args.top:
        meta["sub_top"] = args.top
    return None, {"overrides": overrides, "clk_port": args.clk_port, **meta}


def handler(args: argparse.Namespace) -> int:
    if args.action == "pairs":
        from . import compare

        return compare.cli(args)
    try:
        target, kw = _target(args)
    except study_mod.StudyError as exc:
        print(f"asp asic: {exc}")
        return 2
    if args.action == "explain":
        from . import explain

        return explain.cli(args, target, kw)
    activity = args.activity
    from_study = args.dump_activity is True
    activity_from = args.activity_from
    if isinstance(args.dump_activity, str):
        dumped = str(act_mod.cocotb_dump(args.dump_activity))
        if activity in (None, ""):
            activity = dumped
        else:
            activity_from = dumped
    if (from_study or activity) and not args.route:
        print("asp asic: activity is used by post-route power; add --route")
        return 2
    if args.blackbox:
        kw["blackbox"] = [b.strip() for b in args.blackbox.split(",") if b.strip()]
    if args.force_macro_failure:
        kw["force_macro_failure"] = True
    kw["activity_from"] = activity_from
    kw["workload"] = args.workload
    if not args.route:
        needs = [o for o, v in (("--force-macro-failure", args.force_macro_failure),
                                ("--activity-from", activity_from),
                                ("--workload", args.workload)) if v]
        if needs:
            print(f"asp asic: {', '.join(needs)} need(s) --route")
            return 2
        for k in ("force_macro_failure", "activity_from", "workload"):
            kw.pop(k, None)
    try:
        res = _run(args, target, kw, activity, from_study)
    except (study_mod.StudyError, RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"asp asic: {exc}")
        return 1
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        print(summary(res))
    if res.get("skipped"):  # no ORFS / yosys / OpenSTA: nothing ran, exit 3 (exits.py)
        return exits.code(True, True, args.strict)
    return 0 if res.get("ok") else 1


def _run(args: argparse.Namespace, target: Any, kw: dict[str, Any], activity: str | None,
         from_study: bool) -> dict[str, Any]:
    if args.route:
        return run.route(target, clk_mhz=args.clk_mhz, corner=args.corner, fmax=args.fmax,
                         fmax_iters=args.fmax_iters, activity=activity,
                         activity_scope=args.activity_scope, dump_activity=from_study,
                         memory_mode=args.memory, utilization=args.utilization,
                         workdir=args.workdir, record_to=args.records, jobs=args.jobs,
                         flow_extra={"OR_SEED": str(args.seed)} if args.seed is not None
                         else None, **kw)
    return run.synth(target, clk_mhz=args.clk_mhz, corner=args.corner,
                     memory_mode=args.memory, workdir=args.workdir,
                     record_to=args.records, jobs=args.jobs, **kw)


def summary(res: dict[str, Any]) -> str:
    """One line per record, plus the failure if any."""
    if res.get("skipped"):
        return f"asic: SKIPPED ({res.get('error')})"
    lines = []
    for rec in res.get("records", []):
        m = {k: v["value"] for k, v in rec["metrics"].items()}
        p = rec["params"]
        head = f"asic {rec['tier']} {rec['unit']} {p.get('corner')} @ {p.get('clk_mhz'):g} MHz:"
        if "area_um2" in m:
            lines.append(f"{head} {m['area_um2']} um2, {m.get('cells')} cells, WNS "
                         f"{m.get('wns_ps')} ps, fmax {m.get('fmax_mhz')} MHz"
                         + (f", hold {m['whs_ps']} ps, DRC {m.get('drc_violations')}"
                            if "whs_ps" in m else "")
                         + ("" if rec["ok"] else " [NOT OK: timing violated, see note]"))
        if "power_dyn_w" in m:
            wl = rec.get("workload", "")
            cov = m.get("activity_coverage")
            if wl == "default-activity":
                tag = "default activity, estimated"
            elif rec["estimated"]:
                tag = f"{wl}, coverage {cov}, NOT activity-annotated (see note)"
            else:
                tag = f"{wl}, activity-annotated, coverage {cov}"
            lines.append(f"{head} power dyn {m['power_dyn_w']:.4g} W, leak "
                         f"{m['power_leak_w']:.4g} W ({tag})")
    if not res.get("ok"):
        for name, entry in res.get("corners", {}).items():
            point = entry.get("target", entry)
            if not point.get("ok"):
                lines.append(f"asic {name}: FAILED {point.get('error') or point.get('stage')}")
                tail = [ln for ln in (point.get("log_tail") or "").splitlines() if ln.strip()]
                errs = [ln for ln in tail if "ERROR" in ln or "Error" in ln] or tail[-6:]
                lines += [f"    {ln.strip()}" for ln in errs[-6:]]
                if point.get("flow", {}).get("workdir"):
                    lines.append(f"    logs: {point['flow']['workdir']}")
        if res.get("error"):
            lines.append(f"asic: FAILED {res['error']}")
    lines += [f"WARNING {w}" for w in res.get("warnings", [])]
    if res.get("dirty_warning"):
        lines.append(res["dirty_warning"])
    if res.get("records_file"):
        lines.append(f"records -> {res['records_file']}")
    elif res.get("records"):
        lines.append("no records written (not in a study; pass --records FILE)")
    return "\n".join(lines) or "asic: no result"
