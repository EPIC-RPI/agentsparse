"""``asp fit`` (will the kernel place and route in the region a link gives it, at what
clock) and ``asp fit link`` (the same physical picture of a link's checkpoint). The work
is in :mod:`.fit`; this module is the command line and the record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentsparse import exits
from agentsparse import study as study_mod
from agentsparse.study import build_root

from . import fit


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "fit", help="before a link: place and route the kernel (unit with its shell) in the "
        "region the platform gives it; routability, congestion, clock (route_fpga)")
    p.add_argument("action", nargs="?", choices=("run", "link"), default="run",
                   help="run (default): the fit run of this study's kernel; link: read a "
                   "link's routed or failed checkpoint (.dcp) the same way, no record")
    p.add_argument("dcp", nargs="?", help="link: the checkpoint (.dcp) of a v++ link")
    p.add_argument("--unit", action="append", metavar="NAME",
                   help="run: the units in the kernel, as asp deploy build --unit (default: "
                   "the study's)")
    p.add_argument("--soft-reset", action="store_true",
                   help="run: the kernel with op_soft_reset, as asp deploy build --soft-reset")
    p.add_argument("--kernel", metavar="DIR",
                   help="run: a packaged kernel instead of the study's (an asp deploy build "
                   "directory or its kernel_pkg/ip): exactly the sources a link took")
    p.add_argument("--region", metavar="FILE",
                   help="run: the platform model (default: the U280 platform's, measured from "
                   "a link), its default region or FILE:NAME (FILE:SLR1); 'none': unconfined")
    p.add_argument("--clk-mhz", type=float, help="run: target clock (default: the kernel's)")
    p.add_argument("--budget-min", type=float, default=fit.DEFAULT_BUDGET_S / 60,
                   help="run: minutes of Vivado at most (default %(default)g); past it the "
                   "verdict rests on placement and the router's first pass")
    p.add_argument("--out", metavar="DIR", help="where the run or the link's reports go "
                   "(default: build/fit/ of the study, or of the current directory)")
    p.add_argument("--scope", metavar="INSTANCE", default="auto",
                   help="link: the kernel to read: a compute-unit instance name "
                   "(op_krnl_1, or a TAPA kernel's own name) or a cell path "
                   "(level0_i/ulp/X/inst); "
                   "default auto: the instances the link's own metadata names "
                   "(_x/link/int/xclbin_orig.xml, *.xclbin.info), else --xclbin's")
    p.add_argument("--xclbin", metavar="FILE",
                   help="link: read the compute-unit instance names from this bitstream")
    p.add_argument("--log", metavar="FILE",
                   help="link: the link's impl_1/runme.log when it is not beside the "
                   "checkpoint (one a link hook wrote elsewhere): the placer's and router's "
                   "summaries")
    p.add_argument("--depth", type=int, default=fit.FAILING_DEPTH,
                   help="link: levels below the kernel in the failing-endpoint table "
                   "(default %(default)s)")
    p.add_argument("--write-region", metavar="FILE",
                   help="link: also write the platform model this link implies, every "
                   "dynamic region (pblock ranges, the platform's sites), merged into FILE "
                   "when it exists (asp floorplan calibrate's format)")
    p.add_argument("--shell", metavar="PLATFORM",
                   help="link --write-region: the Vitis platform the checkpoint was linked "
                   "on (default: read from the link's files beside it)")
    from agentsparse.harness.operator.build_options import add_build_options

    add_build_options(p, package_only=False)  # run: the kernel asp deploy build would make
    p.add_argument("--no-record", action="store_true", help="run: do not append a record")
    p.add_argument("--json", action="store_true", help="print the structured result")
    p.set_defaults(func=cmd_fit)


def _root() -> Path | None:
    try:
        return study_mod.load().root
    except study_mod.StudyError:
        return None


def cmd_fit(args: argparse.Namespace) -> int:
    try:
        if getattr(args, "shell", None) and args.action != "link":
            raise fit.FitError("--shell is for asp fit link --write-region")
        if args.action == "link":
            return _link(args)
        return _run(args)
    except (fit.FitError, FileNotFoundError, ValueError, study_mod.StudyError) as exc:
        print(f"asp fit: {exc}")
        return 2


def _link(args: argparse.Namespace) -> int:
    if not args.dcp:
        raise fit.FitError("asp fit link <checkpoint.dcp>")
    dcp = Path(args.dcp)
    root = _root() or Path.cwd()
    out = Path(args.out) if args.out else build_root(root) / "fit" / "link" / dcp.parent.name
    shell = region_shell(args, dcp) if args.write_region else None  # before the read
    phys = fit.calibrate(dcp, out, scope=args.scope, xclbin=args.xclbin, depth=args.depth,
                         log=getattr(args, "log", None))
    (out / "link_phys.json").write_text(json.dumps(phys, indent=1, default=str) + "\n")
    if args.write_region:  # every dynamic region, merged into the platform model there
        from agentsparse.floorplan import FloorplanError
        from agentsparse.floorplan import platform as pm

        try:
            pm.save(fit.platform_from_link(phys, shell), args.write_region)
        except FloorplanError as exc:
            raise fit.FitError(str(exc)) from exc
    if args.json:
        print(json.dumps(phys, indent=1, default=str))
    else:
        print("\n".join(fit.render_link(phys)))
        print(f"(JSON: {out / 'link_phys.json'})")
    return 0


def region_shell(args: argparse.Namespace, dcp: Path) -> str | None:
    """The shell ``--write-region`` records, settled before Vivado reads the checkpoint:
    ``--shell``, else the link's own files beside it. When the file there names a shell,
    the reading must be of it (refused now, not after the read). When neither names one,
    the model is written without a shell, as before shells were recorded, with a warning:
    asp fit reads it; asp floorplan solve asks for a shell."""
    import sys

    from agentsparse.floorplan import FloorplanError
    from agentsparse.floorplan import platform as pm
    from agentsparse.floorplan.calibrate import shell_of_link

    shell = getattr(args, "shell", None) or shell_of_link(dcp)
    target = Path(args.write_region)
    try:
        held = pm.load(target).get("shell") if target.is_file() else None
    except FloorplanError as exc:
        raise fit.FitError(str(exc)) from exc
    if held and shell and held != shell:
        raise fit.FitError(f"{target} is of shell {held}; this checkpoint's is {shell}: write "
                           "another file (one file per part and shell)")
    if held and not shell:
        raise fit.FitError(f"{target} is of shell {held}, and no shell is named beside "
                           f"{dcp.name}: give --shell {held} if the link was built on it")
    if not shell:
        print(f"asp fit: WARNING: no shell named beside {dcp.name} (--shell): the platform "
              f"model {target} is written without one; asp floorplan solve will ask for it",
              file=sys.stderr)
    return shell


def _packaged_header(kernel_dir: Path) -> Path | None:
    """The study header a packaged kernel compiles with: ``params.svh`` in the staged IP's
    include directory (``kernel_pkg/ip/include``), else the first directory of
    ``build.json``'s include path that holds one (a prepared, not yet staged build)."""
    from .params import HEADER

    name = HEADER["rtl"].name
    staged = kernel_dir / "kernel_pkg" / "ip" / "include" / name
    if staged.is_file():
        return staged
    build = kernel_dir / "build.json"
    if build.is_file():
        for d in str(json.loads(build.read_text()).get("include_dir", "")).split(","):
            if d and (Path(d) / name).is_file():
                return Path(d) / name
    return None


def package_studies(doc: dict[str, Any]) -> list[str]:
    """The studies a packaged kernel's units came from (``build.json``: each study unit's
    ``study``, and the ``studies`` provenance), resolved."""
    roots = {str(r.get("study")) for r in (doc.get("study_units") or {}).values()
             if isinstance(r, dict) and r.get("study")}
    roots |= set((doc.get("studies") or {}).keys())
    return sorted(str(Path(r).resolve()) for r in roots)


def foreign_package(kernel: dict[str, Any], root: Path) -> str:
    """Why a packaged kernel cannot be recorded in the study at ``root`` (``""``: it can):
    none of its units came from this study, so a record here would name this study's unit
    and commit for another design."""
    studies = (kernel.get("package") or {}).get("studies") or []
    if not studies or str(Path(root).resolve()) in studies:
        return ""
    return (f"the package {kernel.get('from')} was built from {', '.join(studies)}, not from "
            f"this study ({Path(root).resolve()}): run asp fit --kernel there, or here with "
            "--no-record")


def package_point(kernel_dir: str | Path, root: Path | None = None) -> dict[str, Any]:
    """The study parameters a packaged kernel was built at: ``build.json``'s
    ``study_params`` (``asp deploy build --set``; ``{}``: the base point, or no
    ``build.json``), checked against the packaged header itself when the study is known
    (``root``): a header that holds other values than that point stops the fit, so a record
    never names a point the packaged files do not hold. A stopgap until one design digest
    identifies a staged design; it reads only ``params.svh``'s macros."""
    kernel_dir = Path(kernel_dir)
    build = kernel_dir / "build.json"
    claimed = dict(json.loads(build.read_text()).get("study_params") or {}) \
        if build.is_file() else {}
    header = _packaged_header(kernel_dir)
    if root is None or header is None:
        return claimed
    import re

    from . import params

    defined = dict(re.findall(r"^\s*`define[ \t]+(\w+)[ \t]+(.*?)\s*$", header.read_text(),
                              re.M))
    want = params.effective(root, claimed, use_env=False)  # the package names its point
    wrong = [f"{k} {defined[k]} (the point: {params._literal(v)})" for k, v in want.items()
             if k in defined and defined[k] != params._literal(v)]
    if wrong:
        raise fit.FitError(f"{header} does not hold the point build.json names "
                           f"({params.point_name(claimed)}): " + ", ".join(wrong)
                           + "; package it again (asp deploy build --set ... --package-only)")
    return claimed


def _kernel(args: argparse.Namespace, root: Path | None, out: Path) -> tuple[dict[str, Any],
                                                                             float | None]:
    """The kernel to fit and its clock: a packaged one (``--kernel``), else the study's,
    prepared and staged as ``asp deploy build`` would."""
    if args.kernel:
        given = kernel_options(args)
        if given:
            raise fit.FitError(f"--kernel fits a packaged kernel as it was built; {given} "
                               "would make another one (drop --kernel, or package it so)")
        k = fit.ip_sources(args.kernel)
        build = Path(args.kernel) / "build.json"
        doc = json.loads(build.read_text()) if build.is_file() else {}
        if doc.get("units"):
            k["units"] = list(doc["units"])
        built = " ".join([*(["--soft-reset"] if doc.get("soft_reset") else []),
                          *(["--sequencer"] if doc.get("sequencer") else []),
                          *(f"--engines {u}={(e or {}).get('n', e) if isinstance(e, dict) else e}"
                            for u, e in (doc.get("engines") or {}).items())])
        if built:
            k["options"] = built
        point = package_point(args.kernel, root)  # read from the packaged header too
        if point:  # the point it was packaged at names the record's
            k["study_params"] = point
        k["package"] = {"build_id": doc.get("build_id"), "studies": package_studies(doc)}
        return k, doc.get("clk_mhz")
    if root is None:
        raise fit.FitError("not in a study: run asp fit in one, or name a packaged kernel "
                           "(--kernel <asp deploy build directory>)")
    st = study_mod.load(root)
    harness = st.harness.get("name")
    if harness not in fit.FIT_HARNESSES:
        raise fit.FitError(f"the {harness} harness: asp fit builds the operator shell's kernel "
                           "(--kernel takes any packaged kernel); asp deploy build asks for "
                           "no fit record here")
    from agentsparse.harness.memory_path.fpga import build as mp_build
    from agentsparse.harness.operator import cli as op_cli

    ns = argparse.Namespace(**{**vars(args), "src": None})  # the deploy build options
    prep = op_cli.prepare_kernel(ns, root, out / "kernel")
    staged = mp_build.stage_ip(prep, out / "kernel_ip")
    opts = kernel_options(args)
    k = {"top": prep["name"], "clk_port": "ap_clk", "sources": staged["sources"],
         "include_dirs": [str(Path(staged["ip_dir"]) / "include")],
         "from": f"study {st.name}: units {prep['units']}" + (f"; {opts}" if opts else ""),
         "units": list(prep["units"])}
    if opts:
        k["options"] = opts
    return k, prep.get("clk_mhz")


#: the asp deploy build options that change the kernel's RTL (link-time options such as
#: --strategy or --bind change the link, not what asp fit places; they are taken and named)
KERNEL_FLAGS = ("soft_reset", "sequencer", "no_dense_small", "profile", "ila", "phys_opt")
KERNEL_VALUES = ("engines", "dispatch", "engine_pcs", "bind", "strategy", "slr")


def kernel_options(args: argparse.Namespace) -> str:
    """The kernel options given, as ``asp deploy build`` spells them (``""``: none)."""
    out = [f"--{k.replace('_', '-')}" for k in KERNEL_FLAGS if getattr(args, k, False)]
    for k in KERNEL_VALUES:
        v = getattr(args, k, None)
        for one in (v if isinstance(v, list) else [v] if v else []):
            out.append(f"--{k.replace('_', '-')} {one}")
    return " ".join(out)


def _run(args: argparse.Namespace) -> int:
    root = _root()
    base = Path(args.out) if args.out else (
        build_root(root) if root else Path.cwd() / "build") / "fit"
    base = base.resolve()
    kernel, kclk = _kernel(args, root, base)
    if root is not None and not args.no_record and (why := foreign_package(kernel, root)):
        raise fit.FitError(why)
    region = None if (args.region or "").lower() == "none" else fit.load_region(args.region)
    clk = args.clk_mhz or kclk or (float(study_mod.load(root).target.get("clk_mhz", 300))
                                     if root else 300.0)
    res = fit.run(kernel, base / "vivado", clk_mhz=float(clk), region=region,
                  budget_s=args.budget_min * 60)
    if kernel.get("units"):
        res["units"] = kernel["units"]
    if kernel.get("options"):
        res["kernel_options"] = kernel["options"]
    if kernel.get("study_params"):
        res["study_params"] = kernel["study_params"]
    if kernel.get("package"):
        res["package"] = kernel["package"]
    (base / "fit.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    written = None
    # a run the budget stopped before placement ended leaves a record too (ok false, no
    # verdict): its synthesis counts and the stage it reached are a trace of the attempt
    stopped = res.get("stage") == "synth" and res.get("timed_out")
    if root is not None and not args.no_record and (
            stopped or res.get("stage") in ("placed", "routed", "done")):
        written = record(root, res)
    if args.json:
        print(json.dumps(res, indent=1, default=str))
    else:
        print("\n".join(fit.render_run(res)))
        print(f"(JSON: {base / 'fit.json'}" + (f"; record {written['id']}" if written else "")
              + ")")
    v = res.get("verdict") or {}
    if v.get("call") in ("no result", "not timed"):
        return exits.FAILED
    if v.get("call") == "no verdict":  # stopped by the budget: no answer, no failure
        return exits.GAPS
    return 0


UNIT_SHARE = ("lut", "ff", "dsp", "bram_tiles", "lut_as_memory")


def unit_share(work: Path, unit: str) -> dict[str, Any]:
    """The unit's own share of the fitted kernel, from the routed (else synthesized)
    hierarchical utilization: every instance of module ``unit`` summed (an engine array has
    several), as ``unit_<resource>`` metrics and ``unit_instances``; empty when the report
    is missing or no instance of the unit kept its own row."""
    from agentsparse.hwtools import vivado

    for name in ("route_utilization_hier.rpt", "synth_utilization_hier.rpt"):
        f = work / name
        if not f.is_file():
            continue
        h = vivado.parse_utilization_hier(f.read_text(errors="replace"), max_depth=64)
        insts = [i for i in (h or {}).get("instances", []) if i["module"] == unit]
        # an instance inside another instance of the unit is counted with its parent
        top = [i for i in insts if not any(i["path"].startswith(o["path"] + "/")
                                           for o in insts)]
        if not top:
            continue
        out: dict[str, Any] = {"unit_instances": (len(top), "count")}
        for k in UNIT_SHARE:
            vals = [i.get(k) for i in top if isinstance(i.get(k), int | float)]
            if vals:
                out[f"unit_{k}"] = (sum(vals), "count")
        return out
    return {}


def record(root: Path, res: dict[str, Any]) -> dict[str, Any] | None:
    """The fit as a ``route_fpga`` cost record of the study's unit: ``params.fit`` names
    the region (a fit point is not an out-of-context point), ``ok`` is "routed, setup timing
    met" (a negative ``wns_ns`` is "timing missed", results contract). What it
    measured is the whole kernel (``tools.fit_scope = kernel``, its units in
    ``tools.fit_units``): ``lut``, ``ff``, ... are the kernel's; the unit's own share, where
    the hierarchical report has it, is ``unit_lut``, ``unit_ff``, ... (:func:`unit_share`)."""
    from . import params
    from .records import Recorder

    st = study_mod.load(root)
    v = res["verdict"]
    u = res.get("synth_utilization") or {}
    fp = ((res.get("phys") or {}).get("footprint")) or {}
    metrics: dict[str, Any] = {
        "lut": u.get("lut"), "ff": u.get("ff"), "dsp": u.get("dsp"),
        "bram_tiles": u.get("bram_tiles"), "lut_as_memory": (u.get("lut_as_memory"), "count"),
        "wns_ns": v.get("wns_ns"), "place_wns_ns": (v.get("place_wns_ns"), "ns"),
        "fit_clock_mhz": (v.get("clock_mhz"), "MHz"),
        "routed": (v.get("routed"), "bool") if v.get("routed") is not None else None,
        "router_congestion_level": (v.get("router_level"), "1"),
        "router_congested_tiles_pct": (v.get("router_tiles_pct"), "1"),
        "route_overlaps_first": (v.get("overlaps_first"), "count"),
        "unroutable_nets": (v.get("failed_signals"), "count"),
        "region_lut_density": (fp.get("lut_density"), "fraction"),
        "link_clock_mhz": (v.get("link_mhz"), "MHz"),
    }
    work = Path(res["workdir"])
    metrics.update(unit_share(work, st.top))
    units = res.get("units") or []
    # the point the kernel was packaged at (asp fit --kernel of an asp deploy build --set
    # directory), not the study's base values nor ASP_PARAMS: the package names its point
    point = dict(res.get("study_params") or {})
    rec = Recorder(root, params.effective(root, point, use_env=not res.get("package")))
    placed = res.get("stage") in ("placed", "routed", "done")
    note = (f"asp fit: the whole kernel ({res['top']}, units {', '.join(units) or 'unknown'}; "
            f"{res.get('kernel_from')}), not the unit alone, "
            + ("placed and routed" if placed else "synthesized and stopped before placement "
               "ended, for")
            + f" out of context in {res['region']} with clock uncertainty "
            f"{res['uncertainty_ns']} ns; stage {res['stage']}; verdict {v.get('call')}: "
            f"{v.get('why')}; in a link: {v.get('link_class')}, {v.get('link_note')}; "
            f"calibration: {v.get('calibration')}")
    if "unit_lut" in metrics:
        note += f"; the unit's own share ({st.top}): unit_* metrics"
    wns = v.get("wns_ns")  # a routed fit that misses timing is not ok (results.md, ok)
    timed = (not isinstance(wns, int | float) or isinstance(wns, bool) or wns >= 0) \
        and v.get("call") != "not timed" and not v.get("clock_unverified")
    return rec.add(link="cost", tier="route_fpga", estimated=False, unit=st.top,
                   ok=bool(v.get("routed")) and timed, metrics=metrics,
                   tools={"vivado": res.get("vivado_version") or "vivado", "fit": "region",
                          "fit_class": str(v.get("link_class") or "none"), "fit_scope": "kernel",
                          "fit_call": str(v.get("call")),
                          **({"fit_package": str((res.get("package") or {}).get("build_id"))}
                             if res.get("package") else {}),
                          **({"fit_thin_margin": "true"} if v.get("link_thin") else {}),
                          **({"fit_units": ",".join(units)} if units else {}),
                          **({"fit_options": str(res["kernel_options"])}
                             if res.get("kernel_options") else {})},
                   artifacts=[p for p in (work / "route_timing_summary.rpt",
                                          work / "vivado.log") if p.is_file()],
                   params_extra={"clk_mhz": res["clk_mhz"], "fit": res["region"].split(" ")[0]},
                   note=note)
