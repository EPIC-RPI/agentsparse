"""``asp floorplan calibrate | solve | apply`` (docs/floorplan.md)."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from . import FloorplanError
from . import platform as pm


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "floorplan", help="an open multi-SLR floorplan for a Vitis link: calibrate the "
        "platform from a routed checkpoint, solve with AutoBridge, apply to a TAPA top")
    acts = p.add_subparsers(dest="floorplan_action", metavar="<action>")

    c = acts.add_parser("calibrate", help="Vivado reads a routed checkpoint: per clock region "
                        "the dynamic region's capacity less the platform's logic, and each "
                        "task's routed area (host slot, link kind)")
    c.add_argument("dcp", nargs="?", help="a routed checkpoint of any link on the (board, "
                   "shell); not with --read-only")
    c.add_argument("--out", required=True, metavar="DIR",
                   help="where platform.json, tasks.json and Vivado's files go")
    c.add_argument("--platform", metavar="FILE", help="merge the model into this platform "
                   "file instead of writing DIR/platform.json (one file per part)")
    c.add_argument("--scope", default="auto", metavar="INSTANCE",
                   help="the kernel: compute-unit instance or cell path (default auto: the "
                   "link's own metadata names it; '-': no kernel cell, every placed cell "
                   "counts as the platform's and no task areas: for a small probe kernel)")
    c.add_argument("--xclbin", metavar="FILE", help="read the compute-unit names from it")
    c.add_argument("--memory", metavar="MAP", help="the SLR of each memory, as platforminfo "
                   "lists them: HBM=0,DDR[0]=0,DDR[1]=1 (solve needs it)")
    c.add_argument("--regions", default="pblock_dynamic_SLR*", metavar="GLOB",
                   help="the dynamic-region pblocks (default %(default)s)")
    c.add_argument("--shell", metavar="PLATFORM", help="the Vitis platform the checkpoint "
                   "was linked on (default: read from the link's files beside it)")
    c.add_argument("--read-only", action="store_true",
                   help="no Vivado: read the Tcl's files already in DIR again (the "
                   "checkpoint and shell they record)")
    c.set_defaults(func=cmd_calibrate)

    s = acts.add_parser("solve", help="AutoBridge (external, MIT) with the open CBC solver: "
                        "each task to an SLR within the platform model's capacity")
    s.add_argument("--platform", required=True, metavar="FILE", help="the platform model")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--tapa", metavar="WORK", help="a TAPA work directory (graph.json)")
    src.add_argument("--graph", metavar="FILE", help="a task graph file (docs/floorplan.md)")
    s.add_argument("--areas", metavar="FILE", help="routed task areas (calibrate's "
                   "tasks.json); tasks not in it keep HLS's estimate")
    s.add_argument("--connectivity", required=True, metavar="INI",
                   help="the v++ connectivity file (sp= lines) the link will use")
    s.add_argument("--shell", metavar="PLATFORM", help="the Vitis platform the link will use "
                   "(default: a platform= line of the connectivity file); the platform "
                   "model must be of it")
    s.add_argument("--out", required=True, metavar="DIR")
    s.add_argument("--max-area", type=float, default=0.55,
                   help="AutoBridge's area limit per region (default %(default)s)")
    s.add_argument("--min-area", type=float, default=0.40,
                   help="the lower bound it relaxes from (default %(default)s)")
    s.add_argument("--search-s", type=int, default=300, help="solver time limit, seconds")
    s.add_argument("--occupancy-from", metavar="DIR",
                   help="a routed link's asp fit link output (its phys_regions.tsv): its "
                        "slice occupancy per SLR against what --calibration-floorplan (needed) "
                        "predicted, calibrating rule 1's check (slices, not LUTs) and "
                        "--max-occupancy")
    s.add_argument("--calibration-floorplan", metavar="FILE",
                   help="with --occupancy-from (required with it): the floorplan.json that "
                        "routed link was built from; the factor is the link's occupancy over "
                        "this floorplan's predicted share, per SLR")
    s.add_argument("--max-occupancy", action="append", default=[], metavar="SLOT=FRAC",
                   help="cap a slot's predicted slice occupancy (e.g. 0=0.8 for the SLR of "
                        "a DDR controller, every half of it with --slots half; SLR0R=0.8 for "
                        "one half): its LUT capacity in the solver is lowered to fit")
    s.add_argument("--slots", choices=pm.SLOT_MODES, default="slr",
                   help="the regions tasks are assigned to: slr (whole SLRs, the measured "
                        "recipe; default) or half (each SLR's left and right halves, "
                        "AutoBridge's eight-way partition: a half holding the HBM or static "
                        "logic is seen as such)")
    s.add_argument("--balance", action=argparse.BooleanOptionalAction, default=None,
                   help="minimise the worst slot's predicted occupancy: solve again with one "
                        "occupancy cap on every slot, bisected (default on with --slots half; "
                        "up to 8 solves)")
    s.add_argument("--hls-area", action="append", default=[], metavar="MODULE",
                   help="accept HLS's estimate for every instance of this task module when "
                   "it looks like a stub's (a small HLS task with no routed link yet); "
                   "repeatable")
    s.add_argument("--group", action="append", default=[], metavar="TASK,TASK",
                   help="keep these tasks in one region (a unit and its memory task: the "
                   "solver prices wires, not a round trip's latency); repeatable")
    s.add_argument("--pin", action="append", default=[], metavar="[NAME:]TASKS=SLOTS",
                   help="pre-assign tasks (comma-separated instance names or globs, e.g. "
                        "lin4_lane_*,lin4_fork_0) to a slot (SLR1, SLR1L) or to any of a set "
                        "(SLR1|SLR2); refused when the fixed tasks alone overfill a slot or "
                        "break a cap, or a task has a memory port elsewhere; recorded in "
                        "floorplan.json; repeatable")
    s.add_argument("--whole-slr", action="append", type=int, default=[], metavar="N",
                   help="with --slots half: keep SLR N one slot (Vivado free inside its "
                        "dynamic region, as a whole-SLR floorplan), halves elsewhere; "
                        "repeatable")
    s.add_argument("--rw-ports", default="", metavar="MODULE,...",
                   help="with --slots half: task modules whose async_mmap ports read and write "
                        "(their adapter is priced at 1,979 LUT, read-only at 1,107; graph.json "
                        "does not say which)")
    s.add_argument("--allow-over-full", action="store_true",
                   help="write the floorplan even when a slot is predicted over 100 %% of its "
                        "slices (refused by default, in every mode)")
    s.add_argument("--autobridge", metavar="PYTHON", help="AutoBridge's interpreter (default: "
                   "$ASP_AUTOBRIDGE_PYTHON, else site autobridge_python)")
    s.set_defaults(func=cmd_solve)

    a = acts.add_parser("apply", help="rewrite a copy of a TAPA work directory for the "
                        "floorplan (relay stations, per-SLR reset tree, pipelined control, "
                        "kept hierarchy) and write the pre-place Tcl")
    a.add_argument("work", help="TAPA's work directory (left unchanged)")
    a.add_argument("--floorplan", required=True, metavar="FILE", help="solve's floorplan.json")
    a.add_argument("--out", required=True, metavar="DIR", help="the rewritten copy (new)")
    a.add_argument("--platform", metavar="FILE", help="the platform model: its SLR count "
                   "and pblock names, and checked to be the one solved with")
    a.add_argument("--connectivity", metavar="INI", help="the link's connectivity file: its "
                   "nk= line names the compute unit's cell; checked to be the one solved with "
                   "(default: the one the floorplan records)")
    a.add_argument("--cell", metavar="PATH", help="the kernel's cell in the link, instead of "
                   "the nk= line's (level0_i/ulp/<instance>/inst)")
    a.add_argument("--allow-raw-reset", action="append", default=[], metavar="INSTANCE",
                   help="an instance that may keep the raw ap_rst_n (rule 4 refuses others)")
    a.add_argument("--ctrl-hs", action="append", default=[], metavar="MODULE",
                   help="a custom-RTL task module whose handshake is ap_ctrl_hs as "
                   "asp_fp_ctrl_local expects (apply refuses one outside the control SLR "
                   "without it)")
    a.add_argument("--reset-tree", choices=("slr", "task"), default="slr",
                   help="slr (default): every task reset from its SLR's register; task: a "
                   "register per task fed from it, and the kernel FSM behind two registers. "
                   "Both linked and run on the card (on an adapted copy of the FlexLLM "
                   "decode kernel, a published TAPA design: task took failing reset "
                   "endpoints from 294 to 60, CLB use 7 to 13 points higher; docs/floorplan.md); "
                   "apply warns when an SLR's register would drive more than 64 instances")
    a.set_defaults(func=cmd_apply)
    k = acts.add_parser("check", help="after tapa pack: the .xo holds the rewritten top (by "
                        "hash) and the three helper modules; exit 2 otherwise")
    k.add_argument("work", help="the directory asp floorplan apply wrote")
    k.add_argument("xo", help="the .xo tapa pack made from it")
    k.set_defaults(func=cmd_check)
    p.set_defaults(func=lambda args: (p.print_help(), 2)[1])


def cmd_calibrate(args: argparse.Namespace) -> int:
    from . import calibrate

    out = Path(args.out)
    try:
        memory = pm.parse_memory(args.memory)
        if args.read_only:
            res = calibrate.read(out, shell=args.shell)
        elif not args.dcp:
            raise FloorplanError("give the routed checkpoint (.dcp), or --read-only")
        else:
            res = calibrate.run(args.dcp, out, scope=args.scope, xclbin=args.xclbin,
                                regions=args.regions, shell=args.shell)
        if memory:
            res["platform"]["memory"] = memory
        files = calibrate.write(res, out, Path(args.platform) if args.platform else None)
    except FloorplanError as exc:
        print(f"asp floorplan calibrate: {exc}")
        return 2
    print("\n".join(calibrate.render(res)))
    print(f"(platform model: {files['platform']}; task areas: {files['tasks']})")
    return 0


def _caps(items: list[str]) -> dict[int | str, float]:
    """``0=0.8`` / ``SLR0=0.8`` (an SLR: each of its slots) or ``SLR0R=0.8`` (one half)."""
    out: dict[int | str, float] = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        key = k.strip().upper()
        try:
            cap = float(v)
            slot: int | str = int(key.removeprefix("SLR")) if key.removeprefix(
                "SLR").isdigit() else pm.slot_name(*pm.parse_slot(key))
        except (ValueError, FloorplanError):
            raise FloorplanError(f"--max-occupancy {it!r}: SLOT=FRACTION, e.g. 0=0.8 or "
                                 "SLR0R=0.8") from None
        if not sep or not 0 < cap <= 1:
            raise FloorplanError(f"--max-occupancy {it!r}: SLOT=FRACTION, a fraction in (0, 1]")
        out[slot] = cap
    return out


def cmd_solve(args: argparse.Namespace) -> int:
    from . import graph as gm
    from . import solve

    out = Path(args.out).resolve()
    (out / "floorplan.json").unlink(missing_ok=True)  # never an earlier solve's
    try:
        model = pm.load(args.platform)
        conn_text = Path(args.connectivity).read_text()
        solve.check_shell(model, args.shell or gm.connectivity_platform(conn_text))
        areas = json.loads(Path(args.areas).read_text()) if args.areas else None
        if args.tapa:
            g = gm.from_tapa(args.tapa, areas, hls_ok=frozenset(args.hls_area))
            graph_file = Path(args.tapa) / "graph.json"
        else:
            g = gm.load(args.graph)
            graph_file = Path(args.graph)
            for inst, a in (areas or {}).items():
                if inst in g["tasks"]:
                    g["tasks"][inst].update(area=a, area_from="routed")
        conn = gm.parse_connectivity(conn_text)
        over = gm.port_budget(conn, model.get("shell") or gm.connectivity_platform(conn_text))
        if over:
            raise FloorplanError("; ".join(over))
        slots = args.slots
        balance = args.balance if args.balance is not None else slots == "half"
        cal = solve.occupancy_calibration(
            args.occupancy_from, json.loads(Path(args.calibration_floorplan).read_text())
            if args.calibration_floorplan else None, model, slots) \
            if args.occupancy_from else None
        cal = solve.master_correction(cal, conn, model)
        caps = _caps(args.max_occupancy)
        rw = frozenset(x for x in args.rw_ports.split(",") if x)
        whole = frozenset(args.whole_slr)
        if whole and slots != "half":
            raise FloorplanError("--whole-slr needs --slots half (with whole SLRs everywhere "
                                 "it is the default)")
        bad = sorted(n for n in whole if not 0 <= n < pm.grid(model)["slrs"])
        if bad:
            raise FloorplanError(f"--whole-slr {bad[0]}: no such SLR")
        nontask = solve.nontask_lut(g, rw) if slots == "half" else None
        pins = solve.parse_pins(args.pin, g, model, slots, whole)
        solve.check_pins(pins, g, model, conn, slots, caps, cal, args.max_area, nontask, whole)
        exe = solve.find_autobridge(args.autobridge)
        # with caps (or the balance search) the area limit goes into the device and
        # AutoBridge runs at 1.0 (its min relative to it), so it cannot raise the limit past
        # a cap (solve.RAISED)
        scaled = bool(caps) or balance
        cfg = solve.autobridge_config(
            g, model, conn, max_area=1.0 if scaled else args.max_area,
            min_area=(1.0 if balance else args.min_area / args.max_area) if scaled
            else args.min_area,
            search_s=args.search_s, groups=[g.split(",") for g in args.group],
            work_dir=str(out), slots=slots, nontask=nontask,
            pins=[dict(p) for p in pins], whole=whole)
        device = solve.device_model(model)
        if scaled:
            device = solve.scaled_device(device, args.max_area)
        runs: list[dict] = []
        attempt = [0]

        def run_once(dev: dict) -> dict:
            # numbered before the call: a run that crashes with no result keeps its own
            # directory (since 2026-11-28)
            attempt[0] += 1
            where = out / "runs" / str(attempt[0]) if balance else out
            # a work directory per run: AutoBridge appends its detailed log to one file a
            # minute in it, and a shared one gave a run the previous run's fallback
            res = solve.run_autobridge({**cfg, "work_dir": str(where.resolve())}, dev, where,
                                       exe=exe)
            runs.append({"dir": str(where)})
            why = solve.cap_breaches(solve.autobridge_log(where), slots) if scaled else None
            if why:
                raise FloorplanError(f"the tasks do not fit under the caps: {why} "
                                     f"({where / 'autobridge.log'}); raise a cap or --max-area")
            f = solve.read_result(res, g, model, cal, slots, rw, whole)
            f["whole_split"] = solve.whole_split_check(res, g, dev, model, whole, nontask)
            f["_dir"] = str(where)
            return f

        if balance:
            fp, tried = solve.balanced_solve(run_once, device, model, cal, args.max_area,
                                             slots, caps=caps, whole=whole)
            for name in ("autobridge-config.json", "autobridge-device.json",
                         "autobridge-result.json", "autobridge.log"):
                src = Path(fp["_dir"]) / name
                if src.is_file():
                    (out / name).write_bytes(src.read_bytes())
            fp["balance"] = tried
        else:
            fp = run_once(solve.capped_device(device, model, caps, cal, args.max_area, slots,
                                              whole=whole))
        if not scaled and slots == "half":
            why = solve.cap_breaches(solve.autobridge_log(fp["_dir"]), slots)
            if why:
                fp.setdefault("solver_notes", []).append(
                    f"{why}: the halves may hold more than --max-area of what the platform "
                    "leaves (no cap was given; --balance holds them)")
        fp.pop("_dir", None)
        fp["pins"] = [{k: v for k, v in p.items() if not k.startswith("_")} for p in pins]
        if nontask is not None:
            fp["nontask"] = {"lut": sum(nontask.values()), "rw_ports": sorted(rw),
                             "how": "inbound FIFOs and async_mmap adapters per task (costs "
                                    "measured on a routed link), relay stations per "
                                    "crossing; not yet compared with a routed link's "
                                    "non-task logic"}
        fp.setdefault("solver_notes", []).extend(solve.master_check(cal, conn))
    except (FloorplanError, OSError, ValueError, KeyError) as exc:
        print(f"asp floorplan solve: {exc}")
        return 2
    log = out / "autobridge.log"
    fp["occupancy_calibration"] = cal
    extra = []
    if cal and cal.get("floorplan_platform"):
        from .apply import capacity_sha256

        if cal["floorplan_platform"] != capacity_sha256(args.platform):
            extra.append("the occupancy calibration's floorplan was solved with another "
                         "platform model (capacities or memory map differ): its factor is of "
                         "that model's units")
    fp["max_occupancy"] = {str(k): v for k, v in caps.items()}
    fp["warnings"] = (extra + fp.pop("solver_notes", []) + (fp.pop("whole_split", None) or [])
                      + solve.occupancy_warnings(fp) + solve.floor_warnings(fp, cal)
                      + solve.area_warnings(g, areas)
                      + solve.ddr_check(fp, model, conn, caps=caps) + solve.sll_warnings(fp)
                      + solve.bundle_warnings(fp, fp.get("pins"))
                      + solve.log_warnings(log.read_text(errors="replace")
                                           if log.is_file() else ""))
    fp["area_from"] = {k: sum(1 for t in g["tasks"].values() if t.get("area_from") == k)
                       for k in ("routed", "hls")}
    # the rest: areas the task graph file gives (--graph)
    fp["area_from"]["given"] = len(g["tasks"]) - sum(fp["area_from"].values())
    fp["shell"] = model.get("shell")
    fp["inputs"] = solve.inputs(graph=graph_file, platform=Path(args.platform),
                                connectivity=Path(args.connectivity),
                                areas=Path(args.areas) if args.areas else None)
    if solve.over_full(fp) and not args.allow_over_full:
        # in every mode, not only the balance's choice (2026-11-28, a review: --no-balance
        # with caps on some slots let an uncapped one through over 100 %)
        keep = out / "floorplan-over-full.json"
        keep.write_text(json.dumps(fp, indent=1) + "\n")
        w = solve.worst_slot(fp)
        print(f"asp floorplan solve: no floorplan: {w[0]} is predicted at {100 * w[1]:.0f} % of "
              "its slices (over 100 %); cap it (--max-occupancy), pin tasks away, or keep it "
              f"with --allow-over-full (the solve: {keep})")
        return 2
    if args.allow_over_full:  # recorded, with the slot it let through (None: none was over)
        w = solve.worst_slot(fp)
        fp["allow_over_full"] = True
        fp["over_full_slot"] = w[0] if solve.over_full(fp) else None
    (out / "floorplan.json").write_text(json.dumps(fp, indent=1) + "\n")
    af = fp["area_from"]
    print(f"asp floorplan solve: {len(fp['slr'])} tasks (areas: {af['routed']} routed, "
          f"{af['hls']} HLS estimate, {af['given']} from the graph file), "
          f"strategy {fp['strategy']}, shell {fp['shell']}")
    for n, u in fp["slot_use"].items():
        share = u["of_free"]["LUT"]
        lines = (f"  {n:<6} {u['tasks']:>3} tasks, LUT {u['area']['LUT']:,} kernel + "
                 f"{u['platform_lut']:,} platform")
        occ = u.get("occupancy")
        print(lines + (f" ({100 * share:.1f} % of what the platform leaves)" if share else "")
              + (f"; predicted slice occupancy {100 * occ:.0f} %" if occ is not None else
                 f"; LUT share {100 * u['of_sites']['LUT']:.0f} % (no occupancy calibration)"
                 if u["of_sites"]["LUT"] is not None else ""))
    w = solve.worst_slot(fp)
    if w:
        print(f"  worst slot: {w[0]} at a predicted {w[2]} of {100 * w[1]:.0f} %"
              + (f" after {len(fp['balance'])} solves (--balance: "
                 + ", ".join("first" if r["cap"] is None else
                             f"cap {100 * r['cap']:.0f} % {r['status'].lower()}"
                             + (f" (SLL {100 * r['sll']:.0f} %)" if r.get("sll") else "")
                             for r in fp["balance"]) + ")" if fp.get("balance") else ""))
    cross = sum(1 for f in fp["fifos"].values() if f["dist"])
    print(f"  FIFOs between SLRs: {cross} of {len(fp['fifos'])}"
          + (f"; between slots: {sum(1 for f in fp['fifos'].values() if f['hops'])}"
             if fp.get("slots") == "half" else "")
          + "; FIFO wires per boundary: "
          + (", ".join(f"{b} {n:,}" for b, n in fp["boundary_wires"].items()) or "none")
          + (" (per half: " + ", ".join(
              f"{b} {n:,} of {fp['half_boundary_capacity'].get(b, 0):,}"
              + (f" ({fp['whole_arrivals'][b]:,} from a whole SLR)"
                 if (fp.get("whole_arrivals") or {}).get(b) else "")
              for b, n in fp["half_boundary_wires"].items()) + ")"
             if fp.get("half_boundary_wires") else ""))
    for b, rows in (fp.get("bundles") or {}).items():
        if rows:
            print(f"  widest crossing at one task, boundary {b}: "
                  + ", ".join(f"{t} {n:,}" for t, n in rows[:3]))
    for rt in fp["round_trips"]:
        print(f"  round trip {' <-> '.join(rt['tasks'])} crosses {rt['boundaries']} SLR "
              f"boundaries ({', '.join(rt['fifos'])}); --group keeps them together")
    for w in fp["warnings"]:
        print(f"  WARNING {w}")
    print(f"(floorplan: {out / 'floorplan.json'}; AutoBridge's files beside it)")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    from agentsparse.hwtools.site import tool_path

    from . import apply as ap

    try:
        fp = json.loads(Path(args.floorplan).read_text())
        n, pblocks = None, None
        if args.platform:
            model = pm.load(args.platform)
            regs = {r["slr"]: r["pblock"] for r in (model.get("regions") or {}).values()
                    if r.get("slr") is not None}
            if regs:
                n, pblocks = max(regs) + 1, regs
        rep = ap.apply(args.work, fp, args.out, cell=args.cell, connectivity=args.connectivity,
                       platform=args.platform, n_slrs=n, pblocks=pblocks,
                       allow_raw_reset=tuple(args.allow_raw_reset),
                       ctrl_hs=tuple(args.ctrl_hs), reset_tree=args.reset_tree)
    except (FloorplanError, OSError, ValueError) as exc:
        print(f"asp floorplan apply: {exc}")
        return 2
    rw = rep["reset_rewired"]
    print(f"asp floorplan apply: {rep['top']} rewritten in {args.out}; kernel cell "
          f"{rep['cell']} ({rep['cell_from']})")
    for note in rep["checked"]:
        print(f"  {note}" if note.startswith("WARNING") else f"  checked: {note}")
    print(f"  relay stations: {len(rep['relays'])}; intra-SLR FIFOs pinned: "
          f"{sum(len(v) for v in rep['intra_fifos'].values())}; tasks with pipelined control: "
          f"{len(rep['ctrl_pipelined'])}; kept hierarchies: {len(rep['kept'])}; the Tcl pins "
          f"{rep['pins_wanted']} patterns")
    loads = ap.reset_loads(rep)
    print(f"  reset tree: {rep['reset_tree']}"
          + (" (a register per task)" if rep["reset_tree"] == "task" else
             " (one register per SLR; instances it drives: "
             + ", ".join(f"SLR{s} {n}" for s, n in sorted(loads.items())) + ")"))
    for w in ap.reset_warnings(rep):
        print(f"  WARNING {w}")
    print(f"  reset from the SLR stages: {len(rw['tasks'])} tasks, {len(rw['fifos'])} FIFOs, "
          f"{len(rw['relays'])} relay stations, {len(rw['async_mmap'])} async_mmap; raw "
          f"ap_rst_n kept: {', '.join(rep['raw_reset_kept']) or 'none'}")
    tapa = tool_path("tapa") or "tapa"
    xo = Path(args.out).resolve().with_suffix(".xo")
    custom = " --custom-rtl <the custom RTL's directory>" if rep["custom_rtl"] else ""
    print("Next: pack (tapa pack runs Vivado: a host slot; pack alone, a later tapa synth "
          "would regenerate the top) and link with the pre-place Tcl:")
    print(f"  asp slots run --kind synth -- {shlex.quote(tapa)} --work-dir "
          f"{shlex.quote(str(Path(args.out).resolve()))} pack -o {shlex.quote(str(xo))}{custom}")
    print(f"  asp slots run --kind link -- v++ -l ... --vivado.prop "
          f"run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE={rep['tcl']} {shlex.quote(str(xo))}")
    print(rep["checklist"])
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from . import apply as ap

    try:
        problems = ap.check_xo(args.work, args.xo)
    except FloorplanError as exc:
        print(f"asp floorplan check: {exc}")
        return 2
    if problems:
        print(f"asp floorplan check: {args.xo} is not the packed rewrite of {args.work}:")
        for pr in problems:
            print(f"  {pr}")
        return 2
    print(f"asp floorplan check: {args.xo} holds the rewritten top and the three helpers")
    return 0
