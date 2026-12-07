"""``synth`` (pre-layout, tier ``synth_asic``) and ``route`` (OpenROAD post-route, tier
``route_asic``) on ASAP7, for a study or for explicit sources.

Both tiers run the same ORFS synthesis (yosys + ABC against the corner's libraries, at
the target clock) and the same OpenSTA sign-off script, so a ``synth_asic`` and a
``route_asic`` record of one point differ only by layout: ``asp results fidelity
--metric area_um2 --low synth_asic --high route_asic`` compares like with like. Both carry
``corner`` and ``clk_mhz`` in their params.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from agentsparse.study import build_root

from ..hwtools import launch
from ..hwtools.site import subprocess_env
from . import activity as act_mod
from . import design as design_mod
from . import memory, orfs, platform, records, reports
from .design import Design

TCL = Path(__file__).resolve().parent / "tcl" / "signoff.tcl"
NOT_LOGIC = r"^(FILLER|TAPCELL|DECAP)"
SETUP_SLACK_GOAL = 0.03  # fmax search stops once slack is under this fraction of the period
# Stages whose failure a larger core usually cures: routing congestion and pin access, and
# global placement divergence (measured: GPL-0305 "RePlAce diverged" on a 25k-cell unit
# with wide ports at 40 %, both corners).
RETRY_STAGES = ("gpl_skip_io", "global_place", "detail_place", "global_route",
                "detail_route")
ROUTE_RETRIES = 2  # re-implementations at lower utilization after such a failure
RETRY_UTIL_FACTOR = 0.75
IO_PIN_SPREAD = "-min_distance_in_tracks -min_distance 4"

Target = Design | str | Path | list[str | Path] | None


def resolve(target: Target, *, top: str | None = None,
            include_dirs: list[str | Path] | None = None, clk_port: str = "clk",
            overrides: dict[str, Any] | None = None, **meta: Any) -> Design:
    """A Design from a Design, a study directory (or None: the cwd's study), or sources."""
    if isinstance(target, Design):
        return target
    if isinstance(target, list | tuple):
        if not top:
            raise ValueError("explicit sources need top=")
        return design_mod.explicit(list(target), top, include_dirs=include_dirs,
                                   clk_port=clk_port, **meta)
    d = None
    if meta.get("role") == "baseline":
        # [baseline] params: build the baseline point, record it for the candidate's
        d = design_mod.baseline_point(target, overrides, clk_port=clk_port)
    if d is None:
        d = design_mod.from_study(target, overrides, clk_port=clk_port)
    d.variant = meta.get("variant") or d.variant or ""
    d.role = meta.get("role", d.role) or "candidate"
    if meta.get("sub_top") and meta["sub_top"] != d.top:
        # A sub-module costed on its own (a datapath without its buffers): the records
        # name it as their unit.
        d.top = d.unit = meta["sub_top"]
    return d


def _package_version() -> str:
    """Dynamic ``source.package`` including the framework checkout's git hash when present."""
    from ..results.records import package_version

    return package_version()


def _settle_records(recs: list[dict[str, Any]], start_source: dict[str, Any]) -> None:
    records.settle(recs, start_source)
    pkg = _package_version()
    for r in recs:
        if isinstance(r.get("source"), dict):
            r["source"]["package"] = pkg


def _default_workdir(design: Design) -> Path:
    from ..flow import params as flow_params

    base = design.root if design.root is not None else Path.cwd()
    point_dir = design.point
    if design.role and design.role != "candidate":
        suffix = design.role
        if design.record_params is not None:
            for_pt = flow_params.point_name(design.record_params)
            if for_pt != point_dir:
                suffix = f"{suffix}_{for_pt}"
        point_dir = f"{point_dir}_{suffix}"
    return build_root(base) / point_dir / "asic" / design.top


def _params(design: Design, clk_mhz: float, corner: str) -> dict[str, Any]:
    base = design.params if design.record_params is None else design.record_params
    return {**base, "clk_mhz": clk_mhz, "corner": corner}


def _clk(design: Design, clk_mhz: float | None) -> float:
    if clk_mhz:
        return float(clk_mhz)
    if design.root is not None:
        from .. import study as study_mod

        return float(study_mod.load(design.root).target.get("clk_mhz", 300))
    return float(design.params.get("TARGET_CLK_MHZ", 300))


# ── memories ─────────────────────────────────────────────────────────────────────────


def prepare_memories(plat: platform.Platform, design: Design, mode: str,
                     wd: Path) -> dict[str, Any]:
    """Find asp_ram_sdp / asp_fifo instances; in macro mode swap RAMs for macros.
    Mutates ``design.sources`` in macro mode."""
    if mode not in memory.MODES:
        raise ValueError(f"memory mode must be one of {memory.MODES}")
    found = memory.find_memories(design, plat.yosys)
    mem: dict[str, Any] = {"mode": mode if found.rams else "none", "found": found,
                           "rams": found.rams, "fifos": found.fifos}
    if found.rams:
        memory.check_ports(found.ram_ports)
        if mode == "macro":
            if plat.fakeram is None:
                raise RuntimeError("design has asp_ram_sdp instances but no FakeRAM2.0 "
                                   "checkout (site key fakeram_root); use --memory flops")
            mem.update(memory.apply_macros(design, plat.fakeram, found.rams, wd / "macros"))
        elif mode == "stub":
            mem["stub"] = memory.apply_stub(design, wd / "stub")
    return mem


def flop_array_area(plat: platform.Platform, design: Design, mem: dict[str, Any],
                    cfg: orfs.FlowConfig, wd: Path, jobs: int | None) -> dict[str, Any] | None:
    """Pre-layout area of every flop-array memory shape synthesized alone, by the same
    ORFS synthesis at the same corner and clock, times its instance count."""
    shapes = memory.flop_shapes(mem["found"], mem["mode"])
    if not shapes:
        return None
    total, per = 0.0, {}
    for module, shape in shapes.items():
        name, text = memory.shape_top(module, shape)
        src = wd / f"{name}.sv"
        src.parent.mkdir(parents=True, exist_ok=True)
        if not src.is_file() or src.read_text() != text:
            src.write_text(text)
        libs = [s for s in design.sources
                if memory.defines(s, memory.RAM_MODULE) or memory.defines(s, memory.FIFO_MODULE)]
        alone = design_mod.Design(sources=[*libs, src], top=name,
                                  include_dirs=design.include_dirs)
        flow = orfs.run(plat, alone, cfg, wd / name, jobs=jobs, stop="synth")
        stat = flow.reports / "synth_stat.txt"
        area = orfs.synth_area(stat.read_text(errors="replace")) if stat.is_file() else None
        if area is None:
            return {"ok": False, "error": f"synthesis of {name} failed"}
        per[name] = {"instances": shape["instances"], "area_um2": area}
        total += area * shape["instances"]
    return {"ok": True, "area_um2": round(total, 3), "shapes": per}


def _mem_note(mem: dict[str, Any], flops: dict[str, Any] | None) -> str:
    parts = []
    if mem["mode"] == "macro":
        parts.append(f"asp_ram_sdp as FakeRAM2.0 macros {mem.get('macros')} (0.70 V Liberty "
                     "at every corner)")
    elif mem["mode"] == "flops":
        parts.append("asp_ram_sdp synthesized as flop arrays")
    elif mem["mode"] == "stub":
        parts.append("asp_ram_sdp as REGISTER STUBS (logic only; stub area in "
                     "area_flop_mem_um2)")
    if mem["fifos"]:
        parts.append(f"{len(mem['fifos'])} asp_fifo instance(s) as flops")
    if flops and flops.get("ok"):
        parts.append("area_flop_mem_um2 is their pre-layout area synthesized alone at this "
                     "corner (included in area_um2)")
    return ("; " + "; ".join(parts)) if parts else ""


# ── activity from the study's own testbench ─────────────────────────────────────────


def study_dump(design: Design, wd: Path, *, saif: bool = False) -> Path:
    """Run the top's testbench through the flow's simulation step (``flow.rtl.run_cocotb``,
    the same as ``asp regress``) with Verilator tracing on; return the dump.

    The build is private (``<workdir>/activity``), so the regression's own simulation
    build is untouched; a failing testbench is an error, since its traffic would not
    represent the unit."""
    import os

    from ..flow import rtl as flow_rtl

    if design.root is None:
        raise ValueError("dumping activity from the flow needs a study; pass --activity FILE "
                         "or a testbench directory")
    tb = design.root / "tb" / design.top / f"test_{design.top}.py"
    if not tb.is_file():
        raise FileNotFoundError(f"no testbench {tb.relative_to(design.root)} for the top")
    build = wd / ("activity_saif" if saif else "activity")
    # Pitfall (measured): the cocotb build is reused when only the Verilator arguments
    # changed, so a dump made before TRACE_ARGS existed kept missing every array. The
    # build is keyed by its trace arguments and rebuilt when they change.
    stamp = build / "trace_args.txt"
    want = " ".join(act_mod.TRACE_ARGS) + (" --trace-saif" if saif else "")
    if build.is_dir() and (not stamp.is_file() or stamp.read_text() != want):
        import shutil

        shutil.rmtree(build)
    build.mkdir(parents=True, exist_ok=True)
    stamp.write_text(want)
    saved = {k: os.environ.get(k) for k in ("VERILATOR_TRACE", "EXTRA_ARGS")}
    os.environ["VERILATOR_TRACE"] = "1"  # cocotb's Makefile.verilator adds --trace
    # Pitfall: EXTRA_ARGS on make's command line would replace the fragment's own; arrays
    # beyond Verilator's default trace limit would be missing (act_mod.TRACE_ARGS).
    os.environ["EXTRA_ARGS"] = " ".join(a for a in (saved["EXTRA_ARGS"] or "",
                                                    *act_mod.TRACE_ARGS,
                                                    "--trace-saif" if saif else "") if a)
    try:
        res = flow_rtl.run_cocotb(design.root, design.top, design.sources,
                                  design.include_dirs, build, design.params)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    dump = build / "sim" / design.top / ("dump.saif" if saif else "dump.vcd")
    if not res.get("ok") or not dump.is_file():
        raise RuntimeError(f"testbench of {design.top} did not give {dump.name}: "
                           f"{res.get('error') or res.get('log_tail', '')[-800:]}")
    return dump


# ── sign-off analysis ────────────────────────────────────────────────────────────────


def analyze(plat: platform.Platform, flow: orfs.FlowRun, design: Design, corner: platform.Corner,
            *, macro_libs: list[Path], macro_lefs: list[Path] | None = None,
            activity_tcl: Path | None = None, pre: bool = False, tag: str = "activity",
            timeout: int = 3600) -> dict[str, Any]:
    """OpenSTA sign-off at ``corner`` (``tcl/signoff.tcl``): post-route on the routed
    database and extracted parasitics, or ``pre``-layout on the synthesized netlist."""
    # the liberties ORFS synthesized with (platform.corner_libraries, one setup for both
    # ASAP7 paths): area-corrected copies time exactly as the shipped files
    libs = [*platform.corner_libraries(plat, corner, flow.workdir / "lib_corrected").sta,
            *macro_libs]
    env = {**subprocess_env(), "ASP_LIBS": " ".join(str(p) for p in libs),
           "ASP_ACTIVITY": str(activity_tcl) if activity_tcl else "",
           "ASP_FILL_RE": NOT_LOGIC}
    if pre:
        lefs = [*plat.lefs(), *(macro_lefs or [])]
        env.update(ASP_MODE="pre", ASP_LEFS=" ".join(str(p) for p in lefs),
                   ASP_NETLIST=str(flow.results / "1_synth.v"), ASP_TOP=design.top,
                   ASP_SDC=str(flow.results / "1_synth.sdc"))
    else:
        env.update(ASP_MODE="post", ASP_ODB=str(flow.results / "6_1_fill.odb"),
                   ASP_SDC=str(flow.results / "6_1_fill.sdc"),
                   ASP_SPEF=str(flow.results / "6_final.spef"))
    tag = ("pre" if pre else "post") + (f"_{tag}" if activity_tcl else "_default")
    log = flow.workdir / f"signoff_{corner.name}_{tag}.log"
    proc = launch.openroad(["-no_init", "-exit", str(TCL)], exe=plat.openroad, timeout=timeout,
                           env=env, cwd=flow.workdir)
    text = proc.output if proc.ran else proc.why()
    log.write_text(text)
    vals = reports.parse_asp(text)
    if proc.returncode != 0 or "wns_ps" not in vals:
        return {"ok": False, "error": "sign-off analysis failed", "log": str(log),
                "log_tail": "\n".join(text.splitlines()[-30:])}
    block = reports.reports_block(text)
    groups = reports.path_groups(text)
    paths = flow.workdir / f"paths_{corner.name}_{'pre' if pre else 'post'}.json"
    paths.write_text(json.dumps(groups, indent=2) + "\n")
    ends = re.findall(r"^Endpoint:\s*(\S+)", block, re.M)
    return {"ok": True, "log": str(log), **vals, **reports.critical_path(block),
            "hold_endpoint": ends[1] if len(ends) > 1 else None,
            "path_groups": groups, "paths_file": str(paths)}


def async_metrics(a: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Reset recovery and removal of a sign-off analysis (``tcl/signoff.tcl``) as record
    metrics and a note; nothing when the netlist has no asynchronous set/reset flop."""
    n = int(a.get("async_flops") or 0)
    if not n:
        return {}, ""
    m = {"async_flops": n}
    words = []
    for key, what in (("recovery_ps", "recovery"), ("removal_ps", "removal")):
        if a.get(key) is not None:
            m[key] = round(a[key], 2)
            words.append(f"{what} {m[key]:g} ps"
                         + (" VIOLATED" if m[key] < 0 else ""))
    note = (f"; {n} asynchronous-reset flop(s): reset {', '.join(words) or 'not timed'} "
            "(OpenSTA **async_default** group, the reset port timed like an input at the "
            "io delay; wns_ps/whs_ps include these checks)")
    return m, note


def timing_verdict(wns_ps: float, whs_ps: float | None,
                   drc_violations: int | None = None) -> tuple[bool, str]:
    """A record is ok only when setup, hold and (when checked) DRC all meet."""
    msgs = []
    if wns_ps < 0:
        msgs.append(f"SETUP VIOLATED at the target clock: WNS {wns_ps:.2f} ps")
    if whs_ps is not None and whs_ps < 0:
        msgs.append(f"HOLD VIOLATED after routing: WHS {whs_ps:.2f} ps (hold is repaired at "
                    "CTS with a margin; this flow has no post-route hold repair)")
    if drc_violations is not None and drc_violations > 0:
        msgs.append(f"DRC VIOLATED after routing: {drc_violations} violation(s)")
    return not msgs, "; ".join(msgs)


def _elaborate_vendored(design: Design, wd: Path, out: dict[str, Any]) -> str | None:
    """``design_mod.elaborate_vendored`` into ``<wd>/slang``; None (and ``out["error"]``)
    when slang fails."""
    try:
        note = design_mod.elaborate_vendored(design, wd / "slang")
    except RuntimeError as exc:
        out["error"] = str(exc)
        return None
    if note:
        out["slang"] = note
    return note


# ── pre-layout ───────────────────────────────────────────────────────────────────────


def synth(target: Target = None, *, clk_mhz: float | None = None, corner: str = "tt",
          memory_mode: str = "macro", io_delay_pct: float = 0.2,
          blackbox: list[str] | None = None,
          workdir: str | Path | None = None, record_to: str | Path | None = None,
          write_records: bool = True, jobs: int | None = None,
          **resolve_args: Any) -> dict[str, Any]:
    """ORFS synthesis and pre-layout OpenSTA at each corner (tier ``synth_asic``):
    the first stage of ``route`` and its sign-off script, without layout."""
    plat, why = platform.find()
    design = design_mod.with_library(resolve(target, **resolve_args))
    start_source = records.source_of(design)
    clk = _clk(design, clk_mhz)
    out: dict[str, Any] = {"ok": False, "tier": "synth_asic", "top": design.top,
                           "clk_mhz": clk, "corners": {}, "records": []}
    if plat is None:
        out.update(skipped=True, error=why)
        return out
    if design.missing():
        out["error"] = f"missing sources: {design.missing()}"
        return out
    wd = Path(workdir).resolve() if workdir else _default_workdir(design)
    started = time.monotonic()
    slang_note = _elaborate_vendored(design, wd, out)
    if slang_note is None:
        return out
    bb_info = None
    if blackbox:
        from . import blackbox as bb_mod

        bb_info = out["blackbox"] = bb_mod.apply(design, blackbox, wd / "blackbox",
                                                 plat.yosys)
    mem = prepare_memories(plat, design, memory_mode, wd)
    out["memory"] = _mem_summary(mem)
    tools = platform.versions(plat)
    for c in platform.corners(corner):
        cfg = orfs.FlowConfig(clk_mhz=clk, corner=c, io_delay_pct=io_delay_pct)
        flow = orfs.run(plat, design, cfg, wd / c.name / f"synth_clk{clk:g}",
                        macro_lefs=mem.get("lefs"), macro_libs=mem.get("libs"), jobs=jobs,
                        stop="synth")
        entry: dict[str, Any] = {"flow": orfs.summary(flow)}
        out["corners"][c.name] = entry
        if not flow.ok:
            entry.update(ok=False, error="ORFS synthesis failed", log_tail=flow.log_tail)
            continue
        a = analyze(plat, flow, design, c, macro_libs=mem.get("libs", []),
                    macro_lefs=mem.get("lefs", []), pre=True)
        entry["analysis"] = a
        if not a["ok"]:
            entry.update(ok=False, error=a["error"])
            continue
        flops = flop_array_area(plat, design, mem, cfg, wd / c.name / "mem_alone", jobs)
        entry.update(ok=True, flop_memories=flops)
        ok, why_bad = timing_verdict(a["wns_ps"], None)
        area = a["area_logic_um2"] + a["area_macro_um2"]
        params = _params(design, clk, c.name)
        bb_note = ""
        if bb_info:
            from . import blackbox as bb_mod

            bb = {**bb_info, "stub_area_um2": blackbox_stub_area(
                plat, design, bb_info, cfg, wd / c.name / "blackbox_alone", jobs)}
            if bb["stub_area_um2"] is not None:
                area -= bb["stub_area_um2"]
            params["blackbox"] = bb_mod.label(bb)
            bb_note = "; " + bb_mod.note(bb)
        metrics = {
            "area_um2": round(area, 3), "area_logic_um2": round(a["area_logic_um2"], 3),
            "area_macro_um2": round(a["area_macro_um2"], 3) if a["macros"] else None,
            "area_flop_mem_um2": (flops or {}).get("area_um2"),
            "area_blackbox_stub_um2": bb["stub_area_um2"] if bb_info else None,
            "cells": int(a["cells"]), "seq_cells": int(a["seq_cells"]),
            "wns_ps": round(a["wns_ps"], 2), "tns_ps": round(a["tns_ps"], 2),
            "fmax_mhz": reports.fmax_mhz(cfg.period_ps, a["wns_ps"]),
            "seconds": round(sum(flow.stage_seconds.values()), 1),
        }
        am, async_note = async_metrics(a)
        metrics.update(am)
        gm, path_warn = reports.group_timing(a.get("path_groups") or {}, cfg.period_ps,
                                             cfg.io_delay_pct)
        metrics.update(gm)
        if path_warn:
            out.setdefault("warnings", []).append(path_warn)
        note = (f"pre-layout: ORFS synthesis (yosys + ABC on ASAP7 RVT {c.lib} "
                f"{c.voltage_v:.2f} V {c.temperature_c} C, the routed flow's first stage), "
                "OpenSTA with ideal clock and no wire parasitics; fmax is slack-implied"
                + (f"; {why_bad}" if why_bad else "") + (f"; {path_warn}" if path_warn
                                                          else "") + _mem_note(mem, flops)
                + _paths_note(a) + bb_note + async_note
                + (f"; {slang_note}" if slang_note else "")
                + "".join(f"; {n}" for n in flow.notes))
        out["records"].append(records.make(
            design, tier="synth_asic", metrics=metrics, tools=tools,
            params=params, estimated=True, ok=ok,
            artifacts=[str(flow.workdir), a["paths_file"]], note=note))
    out["seconds"] = round(time.monotonic() - started, 1)
    out["ok"] = bool(out["corners"]) and all(e.get("ok") for e in out["corners"].values()) \
        and all(r["ok"] for r in out["records"])
    _settle_records(out["records"], start_source)
    out["dirty_warning"] = records.dirty_warning(out["records"], design)
    if write_records and out["records"]:
        where = records.append(out["records"], design, record_to)
        out["records_file"] = str(where) if where else None
    return out


def _paths_note(a: dict[str, Any]) -> str:
    text = reports.path_summary(a.get("path_groups") or {})
    return f"; {text}" if text else ""


def _mem_summary(mem: dict[str, Any]) -> dict[str, Any]:
    return {"mode": mem["mode"], "rams": mem["rams"], "fifos": mem["fifos"],
            "macros": mem.get("macros", [])}


# ── post-route ───────────────────────────────────────────────────────────────────────


def _flow_checks(flow: orfs.FlowRun) -> dict[str, Any]:
    route_log = flow.logs / "5_2_TritonRoute.log"
    cts_log = flow.logs / "4_1_cts.log"
    out: dict[str, Any] = {
        "drc_violations": reports.drc_violations(flow.reports / "5_route_drc.rpt"),
        "route_violations": reports.route_violations(route_log.read_text(errors="replace"))
        if route_log.is_file() else None,
    }
    ant = flow.reports / "antenna.log"
    out.update(reports.antenna(ant.read_text(errors="replace")) if ant.is_file()
               else {"antenna_nets": None, "antenna_pins": None})
    out.update(reports.hold_repair(cts_log.read_text(errors="replace")) if cts_log.is_file()
               else {"hold_repair_ran": None, "hold_buffers": None})
    return out


HOLD_RETRIES = 2  # re-implementations after a routed hold violation


def _one_point(plat: platform.Platform, design: Design, cfg: orfs.FlowConfig, workdir: Path,
               mem: dict[str, Any], jobs: int | None) -> dict[str, Any]:
    """One implementation at one clock, with the routing and hold retries."""
    point = _implement(plat, design, cfg, workdir, mem, jobs)
    hold_failures: list[dict[str, Any]] = []
    for _ in range(HOLD_RETRIES):
        # Measured: routing can take more than the CTS hold margin back (topk_matvec TT:
        # no hold violation at CTS with a 10 ps margin, -4.5 ps after routing). There is
        # no post-route hold repair in this build, so re-implement with the margin raised
        # by the violation plus 10 ps; the record states the margin that was used.
        if not point.get("ok") or point["analysis"]["whs_ps"] >= 0:
            break
        whs = point["analysis"]["whs_ps"]
        end = point["analysis"].get("hold_endpoint") or ""
        hold_failures.append({"hold_margin_ps": cfg.hold_margin_ps, "whs_ps": whs,
                              "endpoint": end, "workdir": point["flow"]["workdir"]})
        if mem.get("lefs") and cfg.macro_hold and ".u_macro" in end:
            # The worst hold path ends at a FakeRAM macro (measured: -58.5 ps into a macro
            # data pin): the generator's hold figure, not the logic. Re-implement without
            # hold checks at the macro inputs; the record says so.
            cfg = orfs.FlowConfig(**{**cfg.__dict__, "macro_hold": False,
                                     "utilization": point["utilization_target"]})
            point = _implement(plat, design, cfg, workdir.with_name(f"{workdir.name}_mh"),
                               mem, jobs)
            continue
        margin = round(cfg.hold_margin_ps - whs + 10.0)
        cfg = orfs.FlowConfig(**{**cfg.__dict__, "hold_margin_ps": float(margin),
                                 "utilization": point["utilization_target"]})
        point = _implement(plat, design, cfg, workdir.with_name(f"{workdir.name}_h{margin}"),
                           mem, jobs)
    point["hold_failures"] = hold_failures
    return point


def _implement(plat: platform.Platform, design: Design, cfg: orfs.FlowConfig, workdir: Path,
               mem: dict[str, Any], jobs: int | None) -> dict[str, Any]:
    flow = _orfs(plat, design, cfg, workdir, mem, jobs)
    failed: list[dict[str, Any]] = []
    for _ in range(ROUTE_RETRIES):
        # Measured: a dense core with many ports can fail detailed route on pin access
        # (DRT-0255 near the die edge) at one corner and not the other, or global
        # placement can diverge. Retry with a larger core; the record states the
        # utilization target that was used.
        if flow.ok:
            break
        if flow.failed_stage == "cts" and mem.get("lefs") and cfg.macro_hold:
            # Measured on a design with many macros: CTS hold repair against the FakeRAM
            # hold figure inserted thousands of buffers and detailed placement failed
            # (DPL-0036). Fall back to no hold check at the macro inputs (setup is still
            # checked everywhere), and say so in the record.
            failed.append({"utilization": cfg.utilization, "macro_hold": True,
                           **orfs.summary(flow)})
            cfg = orfs.FlowConfig(**{**cfg.__dict__, "macro_hold": False})
            flow = _orfs(plat, design, cfg, workdir.with_name(f"{workdir.name}_mh"), mem,
                         jobs)
            continue
        if flow.failed_stage not in RETRY_STAGES:
            break
        failed.append({"utilization": cfg.utilization, **orfs.summary(flow)})
        extra = dict(cfg.extra)
        if flow.failed_stage == "detail_route":
            # Measured: detailed route failing on IO pins at the die edge (DRT-0255 in a
            # route box on the boundary), at every utilization; IO pins 2 tracks apart
            # (the placer's default) leave no access. Spread them to 4 tracks.
            extra.setdefault("PLACE_PINS_ARGS", IO_PIN_SPREAD)
        cfg = orfs.FlowConfig(**{**cfg.__dict__,
                                 "utilization": round(cfg.utilization * RETRY_UTIL_FACTOR, 1),
                                 "place_density": None, "extra": extra})
        retry_dir = workdir.with_name(f"{workdir.name}_u{cfg.utilization:g}")
        flow = _orfs(plat, design, cfg, retry_dir, mem, jobs)
    if cfg.extra.get("PLACE_PINS_ARGS"):
        flow.notes.append(f"IO pins placed with {cfg.extra['PLACE_PINS_ARGS']}")
    if not cfg.macro_hold:
        flow.notes.append("HOLD NOT CHECKED at FakeRAM macro inputs (the generator's "
                          "hold model; see the hold re-implementation or CTS failure "
                          "recorded with this point); setup checked everywhere")
    out: dict[str, Any] = {"flow": orfs.summary(flow), "route_failures": failed,
                           "clk_mhz": cfg.clk_mhz, "period_ps": cfg.period_ps,
                           "utilization_target": cfg.utilization, "place_density": cfg.density,
                           "io_delay_pct": cfg.io_delay_pct,
                           "hold_margin_ps": cfg.hold_margin_ps}
    if not flow.ok:
        out.update(ok=False, error=f"ORFS failed at stage {flow.failed_stage}",
                   log_tail=flow.log_tail)
        return out
    base = analyze(plat, flow, design, cfg.corner, macro_libs=mem.get("libs", []))
    out["analysis"] = base
    if not base["ok"]:
        out.update(ok=False, error=base["error"])
        return out
    out["checks"] = _flow_checks(flow)
    out["ok"] = True
    return out


def _met(point: dict[str, Any]) -> bool:
    if not point.get("ok"):
        return False
    a = point["analysis"]
    drc = (point.get("checks") or {}).get("drc_violations")
    return a["wns_ps"] >= 0 and a["whs_ps"] >= 0 and (drc is None or drc == 0)


def _orfs(plat: platform.Platform, design: Design, cfg: orfs.FlowConfig, workdir: Path,
          mem: dict[str, Any], jobs: int | None) -> orfs.FlowRun:
    """One ORFS run under the host-wide ``asic`` job pool (``hwtools.slots``; nested use
    inside a held slot, as the replay cost step does, is a no-op)."""
    from ..hwtools import slots

    with slots.vendor_slot("openroad", pool="asic"):
        return orfs.run(plat, design, cfg, workdir, macro_lefs=mem.get("lefs"),
                        macro_libs=mem.get("libs"), jobs=jobs)


def _flow_of(point: dict[str, Any], top: str) -> orfs.FlowRun:
    """The FlowRun of an implemented point, from its work directory."""
    wd = Path(point["flow"]["workdir"])
    sub = Path("asap7") / top / "base"
    return orfs.FlowRun(ok=True, workdir=wd, results=wd / "results" / sub,
                        reports=wd / "reports" / sub, logs=wd / "logs" / sub,
                        seconds=point["flow"].get("seconds", 0.0),
                        stage_seconds=point["flow"].get("stage_seconds", {}))


def activity_plan(spec: str | Path | None, dump_activity: bool) -> tuple[str | None, list[str]]:
    """``(dump file or None, sources)`` from ``--activity``: a file (RTL annotation from
    it), ``rtl``, ``gate``, or ``rtl,gate`` (from the study's testbench dump, or from the
    file given as ``--activity-from``). ``dump_activity`` alone means ``rtl``."""
    if spec is None:
        return None, ["rtl"] if dump_activity else []
    text = str(spec)
    words = [w.strip() for w in text.split(",") if w.strip()]
    if words and all(w in act_mod.SOURCES for w in words):
        return None, list(dict.fromkeys(words))
    return text, ["rtl"]


def route(target: Target = None, *, clk_mhz: float | None = None, corner: str = "tt",
          fmax: bool = False, fmax_iters: int = 3, activity: str | Path | None = None,
          activity_scope: str | None = None, dump_activity: bool = False,
          activity_from: str | Path | None = None, workload: str | None = None,
          memory_mode: str = "macro", utilization: float = 40.0, io_delay_pct: float = 0.2,
          hold_margin_ps: float = 10.0, fallback: bool = True,
          force_macro_failure: bool = False, blackbox: list[str] | None = None,
          workdir: str | Path | None = None, record_to: str | Path | None = None,
          write_records: bool = True, jobs: int | None = None,
          flow_extra: dict[str, str] | None = None, **resolve_args: Any) -> dict[str, Any]:
    """Floorplan, place, CTS, route and post-route STA/power through ORFS on ASAP7.

    One implementation per corner (each closed with that corner's libraries). With
    ``fmax``, the clock is searched: each step re-implements at the period the previous
    run's slack implies, and ``fmax_mhz`` is the fastest clock that met setup and hold
    after routing. Without it, ``fmax_mhz`` is slack-implied at the target clock. A record
    whose routed setup or hold slack is negative has ``ok: false`` and says why.

    Power: one record at default activity always, plus one per activity source asked for
    (``activity``: a dump file, ``"rtl"``, ``"gate"`` or ``"rtl,gate"``; see
    ``activity_plan``), each naming its source and vector set as ``workload``.
    ``blackbox`` names instances costed as excluded (``asic.blackbox``).
    ``force_macro_failure`` makes the macro implementation fail for real (a test hook
    for the fallback path).
    """
    plat, why = platform.find()
    design = design_mod.with_library(resolve(target, **resolve_args))
    start_source = records.source_of(design)
    clk = _clk(design, clk_mhz)
    out: dict[str, Any] = {"ok": False, "tier": "route_asic", "top": design.top,
                           "clk_mhz": clk, "corners": {}, "records": []}
    if plat is None:
        out.update(skipped=True, error=why)
        return out
    if design.missing():
        out["error"] = f"missing sources: {design.missing()}"
        return out
    wd = Path(workdir).resolve() if workdir else _default_workdir(design)
    started = time.monotonic()
    dump, sources = activity_plan(activity, dump_activity)
    if activity_from is not None:
        dump = str(activity_from)
    from_tb = bool(sources) and dump is None
    if from_tb:
        dump = str(study_dump(design, wd))  # before the macro swap: simulate the real RAM
    rtl_design = design_mod.Design(**{**design.__dict__, "sources": list(design.sources)})
    if _elaborate_vendored(design, wd, out) is None:
        return out
    if blackbox:
        from . import blackbox as bb_mod

        out["blackbox"] = bb_mod.apply(design, blackbox, wd / "blackbox", plat.yosys)
    original = design_mod.Design(**{**design.__dict__, "sources": list(design.sources)})
    mem = prepare_memories(plat, design, memory_mode, wd)
    out["memory"] = _mem_summary(mem)

    act_info: dict[str, Any] | None = None
    if sources:
        scope = activity_scope or design.top
        act = act_mod.load(dump, scope, clock=design.clk_port)
        name = workload or (f"tb/{design.top}" if from_tb else f"file:{Path(dump).name}")
        act_info = {"file": str(dump), "scope": scope, "cycles": act.cycles,
                    "bits": len(act.toggles), "sources": sources, "name": name,
                    "workload": f"rtl:{name}", "activity": act}
        out["activity"] = {k: v for k, v in act_info.items() if k != "activity"}

    tools = platform.versions(plat)
    for c in platform.corners(corner):
        extra = dict(flow_extra or {})
        cfg = orfs.FlowConfig(clk_mhz=clk, corner=c, utilization=utilization,
                              io_delay_pct=io_delay_pct, hold_margin_ps=hold_margin_ps,
                              extra=extra)
        first_cfg = cfg
        if force_macro_failure and mem.get("lefs"):
            # A real ORFS failure of the macro implementation: macro placement from a file
            # that does not exist. The fallback runs with the configuration as given.
            first_cfg = orfs.FlowConfig(**{**cfg.__dict__, "extra": {
                **extra, "MACRO_PLACEMENT": str(wd / "forced_failure_no_such_file.txt")}})
        point = _one_point(plat, design, first_cfg, wd / c.name / f"clk{clk:g}", mem, jobs)
        entry: dict[str, Any] = {"target": point, "search": []}
        if not point.get("ok") and mem["mode"] == "macro" and fallback:
            entry = _macro_fallback(plat, original, cfg, wd, mem, point, jobs)
            out["corners"][c.name] = entry
            if entry["target"].get("ok"):
                stub = original if entry.get("stub_design") is None else entry["stub_design"]
                entry["power"] = power_analyses(plat, entry["target"], stub, c,
                                                entry["stub_mem"], act_info, rtl_design)
                out["records"] += _fallback_records(design, original, entry, c, clk, tools,
                                                    mem, act_info)
            continue
        if fmax and point.get("ok"):
            entry["search"] = _search(plat, design, cfg, wd / c.name, mem, point, fmax_iters,
                                      jobs)
        if point.get("ok"):
            entry["flop_memories"] = flop_array_area(
                plat, design, mem, cfg, wd / c.name / "mem_alone", jobs)
            entry["power"] = power_analyses(plat, point, design, c, mem, act_info, rtl_design)
        out["corners"][c.name] = entry
        if point.get("ok"):
            bb = None
            if out.get("blackbox"):
                bb = {**out["blackbox"], "stub_area_um2": blackbox_stub_area(
                    plat, design, out["blackbox"], cfg, wd / c.name / "blackbox_alone", jobs)}
                entry["blackbox"] = bb
            out["records"] += _route_records(design, entry, c, clk, tools, mem, act_info,
                                             blackbox=bb)
    out["seconds"] = round(time.monotonic() - started, 1)
    failed_act = [
        f"{cname}:{src} ({pa.get('error') or 'activity failed'})"
        for cname, e in out["corners"].items()
        for src, pa in (e.get("power") or {}).items()
        if not pa.get("ok")
    ]
    # A failed activity analysis already wrote an ``ok: false`` record (_route_records).
    out["ok"] = (bool(out["corners"]) and all(e["target"].get("ok")
                                             for e in out["corners"].values())
                 and all(r["ok"] for r in out["records"]))
    if failed_act and not out.get("error"):
        out["error"] = "activity power failed: " + "; ".join(failed_act)
    _settle_records(out["records"], start_source)
    out["dirty_warning"] = records.dirty_warning(out["records"], design)
    if write_records and out["records"]:
        where = records.append(out["records"], design, record_to)
        out["records_file"] = str(where) if where else None
    return out


def blackbox_stub_area(plat: platform.Platform, design: Design, info: dict[str, Any],
                       cfg: orfs.FlowConfig, wd: Path, jobs: int | None) -> float | None:
    """Pre-layout area of every black-box stub synthesized alone (same ORFS synthesis,
    corner and clock), summed over the instances each stands for."""
    total = 0.0
    for d in info["instances"]:
        alone = design_mod.Design(sources=[Path(d["stub_file"])], top=d["stub"],
                                  clk_port=design.clk_port)
        flow = orfs.run(plat, alone, cfg, wd / d["stub"], jobs=jobs, stop="synth")
        stat = flow.reports / "synth_stat.txt"
        area = orfs.synth_area(stat.read_text(errors="replace")) if stat.is_file() else None
        if area is None:
            return None
        total += area * (1 + len(d["also_stubbed"]))
    return round(total, 3)


def power_analyses(plat: platform.Platform, point: dict[str, Any], design: Design,
                   corner: platform.Corner, mem: dict[str, Any],
                   act_info: dict[str, Any] | None, rtl_design: Design) -> dict[str, Any]:
    """The sign-off analysis with each requested activity source on one routed point:
    ``{"rtl": analysis, "gate": analysis}`` (a gate entry carries its simulation too)."""
    if not act_info:
        return {}
    flow = _flow_of(point, design.top)
    libs = mem.get("libs", [])
    out: dict[str, Any] = {}
    act = act_info["activity"]
    if "rtl" in act_info["sources"]:
        mmap = act_mod.macro_pin_map(mem["rams"]) if mem.get("mode") == "macro" else None
        tcl = act_mod.activity_tcl(act, flow.workdir / "activity_rtl.tcl", source="rtl",
                                   macro_map=mmap)
        out["rtl"] = analyze(plat, flow, design, corner, macro_libs=libs, activity_tcl=tcl,
                             tag="rtl")
    if "gate" in act_info["sources"]:
        from . import gatesim

        models = [Path(p).with_suffix(".v") for p in libs]
        sim = gatesim.run(flow.results / "6_final.v", design.top, act_info["file"],
                          act_info["scope"], plat.libs(corner), flow.workdir / "gate_sim",
                          yosys=plat.yosys, clock=design.clk_port,
                          extra_models=[m for m in models if m.is_file()])
        entry: dict[str, Any] = {"sim": {k: v for k, v in sim.items() if k != "activity"}}
        if sim.get("ok"):
            tcl = act_mod.activity_tcl(sim["activity"], flow.workdir / "activity_gate.tcl",
                                       source="gate")
            entry.update(analyze(plat, flow, design, corner, macro_libs=libs,
                                 activity_tcl=tcl, tag="gate"))
        else:
            entry.update(ok=False, error=sim.get("error"))
        out["gate"] = entry
    return out


def _macro_fallback(plat: platform.Platform, original: Design, cfg: orfs.FlowConfig, wd: Path,
                    mem: dict[str, Any], failed: dict[str, Any],
                    jobs: int | None) -> dict[str, Any]:
    """The macro implementation failed: route the logic with each RAM as a register stub,
    so the record can carry post-route logic plus the macros' abstract (LEF) area."""
    stub_design = design_mod.Design(**{**original.__dict__, "sources": list(original.sources)})
    smem = prepare_memories(plat, stub_design, "stub", wd)
    point = _one_point(plat, stub_design, cfg, wd / cfg.corner.name / f"stub_clk{cfg.clk_mhz:g}",
                       smem, jobs)
    entry: dict[str, Any] = {"target": point, "search": [], "fallback_from": {
        "error": failed.get("error"), "workdir": failed.get("flow", {}).get("workdir"),
        "failed_stage": failed.get("flow", {}).get("failed_stage")}, "stub_mem": smem,
        "stub_design": stub_design}
    if point.get("ok"):
        entry["flop_memories"] = flop_array_area(plat, stub_design, smem, cfg,
                                                 wd / cfg.corner.name / "stub_alone", jobs)
    return entry


def macro_abstract_area(mem: dict[str, Any]) -> float:
    """Footprint of every macro instance from its LEF (the generated abstract)."""
    sizes = {Path(p).stem: orfs.lef_size(Path(p)) for p in mem.get("lefs", [])}
    total = 0.0
    for r in mem["rams"]:
        for _, w in memory.slices(memory.RamShape(r["aw"], r["dw"])):
            sw, sh = sizes[memory.RamShape(r["aw"], w).macro]
            total += sw * sh
    return round(total, 3)


def _fallback_records(design: Design, original: Design, entry: dict[str, Any],
                      corner: platform.Corner, clk: float, tools: dict[str, Any],
                      mem: dict[str, Any], act_info: dict[str, Any] | None
                      ) -> list[dict[str, Any]]:
    recs = _route_records(original, entry, corner, clk, tools, entry["stub_mem"], act_info)
    macro_area = macro_abstract_area(mem)
    fb = entry["fallback_from"]
    for rec in recs:
        rec["estimated"] = True
        rec["note"] = (f"FALLBACK: the macro implementation failed ({fb['error']}; "
                       f"{fb['workdir']}). Logic routed with each asp_ram_sdp as a register "
                       f"stub; area_macro_um2 is the macros' abstract footprint (FakeRAM LEF, "
                       f"not placed); area_um2 = routed logic - RAM stub area (pre-layout, "
                       "area_ram_stub_um2) + macro area; "
                       "timing and power are the logic's and the stubs' only. " + rec["note"])
        m = rec["metrics"]
        if "area_um2" in m:
            # Only the RAM stubs are subtracted: area_flop_mem_um2 also holds the FIFOs,
            # which are real logic (measured on ram_user: 51.4 of its 121.9 um2).
            shapes = (entry.get("flop_memories") or {}).get("shapes", {})
            stub = sum(v["area_um2"] * v["instances"] for k, v in shapes.items()
                       if k.startswith(memory.RAM_MODULE))
            m["area_ram_stub_um2"] = records.metric("area_ram_stub_um2", round(stub, 3))
            logic = m["area_logic_um2"]["value"]
            m["area_macro_um2"] = records.metric("area_macro_um2", macro_area)
            m["area_um2"] = records.metric("area_um2", round(logic - stub + macro_area, 3))
    return recs


def _search(plat: platform.Platform, design: Design, cfg: orfs.FlowConfig, base: Path,
            mem: dict[str, Any], first: dict[str, Any], iters: int,
            jobs: int | None) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    last = first
    for _ in range(iters):
        period, wns = last["period_ps"], last["analysis"].get("wns_ps")
        if wns is None or period - wns <= 0:
            break
        if _met(last) and wns < SETUP_SLACK_GOAL * period:
            break
        # The slack-implied period, plus a 1 % guard so a rerun that lands within noise
        # of the implied point still meets.
        new_period = round((period - wns) * 1.01, 1)
        if abs(new_period - period) < 1.0:
            break
        mhz = round(1e6 / new_period, 1)
        step_cfg = orfs.FlowConfig(**{**cfg.__dict__, "clk_mhz": mhz,
                                      "utilization": last["utilization_target"]})
        point = _one_point(plat, design, step_cfg, base / f"clk{mhz:g}", mem, jobs)
        steps.append(point)
        if not point.get("ok"):
            break
        last = point
    return steps


def best_fmax(entry: dict[str, Any]) -> tuple[float | None, str]:
    """Fastest clock that met setup and hold after routing, else the slack-implied one."""
    met = [p for p in [entry["target"], *entry["search"]] if _met(p)]
    if met and entry["search"]:
        return max(p["clk_mhz"] for p in met), \
            "search: fastest routed clock with WNS >= 0 and WHS >= 0"
    t = entry["target"]
    return reports.fmax_mhz(t["period_ps"], t["analysis"]["wns_ps"]), \
        "slack-implied at the target clock (period - WNS)"




def _power_metrics(a: dict[str, Any], with_macros: bool) -> dict[str, Any]:
    out = {"power_dyn_w": a["power_internal_w"] + a["power_switching_w"],
           "power_leak_w": a["power_leak_w"], "power_total_w": a["power_total_w"],
           "power_internal_w": a["power_internal_w"],
           "power_switching_w": a["power_switching_w"],
           "power_macro_dyn_w": None, "power_macro_leak_w": None}
    if with_macros:
        out.update(power_macro_dyn_w=a.get("power_macro_dyn_w"),
                   power_macro_leak_w=a.get("power_macro_leak_w"))
    return out


ACTIVITY_PARTS = {
    "rtl": ("activity_inputs_annotated", "activity_inputs_total", "activity_regs_annotated",
            "activity_regs_total", "activity_macro_pins_annotated",
            "activity_macro_pins_total", "activity_named_nets_annotated"),
    "gate": ("activity_nets_annotated", "activity_nets_total"),
}


def _activity_record(source: str, pa: dict[str, Any], a: dict[str, Any],
                     act_info: dict[str, Any]) -> tuple[dict[str, Any], bool, bool, str]:
    """Metrics, estimated, ok-for-evidence and note of one activity-annotated power record."""
    metrics = _power_metrics(pa, bool(a["macros"]))
    metrics["power_dyn_default_w"] = a["power_internal_w"] + a["power_switching_w"]
    cov = float(pa.get("activity_coverage", 0.0))
    metrics["activity_coverage"] = round(cov, 4)
    metrics["activity_cycles"] = act_info["cycles"]
    for k in ("activity_matched", "activity_unmatched", *ACTIVITY_PARTS[source]):
        if k in pa:
            metrics[k] = int(pa[k])
    evidence_ok = True
    if source == "rtl":
        how = (f"activity from the RTL dump {act_info['file']} scope {act_info['scope']} "
               f"({act_info['cycles']:g} cycles), mapped onto the netlist: "
               f"{metrics.get('activity_inputs_annotated')}/{metrics.get('activity_inputs_total')} "
               f"input ports, {metrics.get('activity_regs_annotated')}/"
               f"{metrics.get('activity_regs_total')} flip-flops by name, "
               f"{metrics.get('activity_macro_pins_annotated')}/"
               f"{metrics.get('activity_macro_pins_total')} macro read pins, "
               f"{metrics.get('activity_named_nets_annotated')} other named nets; the rest "
               "propagated by OpenSTA")
    else:
        sim = pa.get("sim", {})
        metrics["gate_bit_exact"] = bool(sim.get("bit_exact"))
        metrics["gate_mismatched_cycles"] = sim.get("mismatched_cycles")
        from .gatesim import MISMATCH_TOLERANCE

        bad_cycles = int(sim.get("mismatched_cycles") or 0)
        evidence_ok = bad_cycles <= MISMATCH_TOLERANCE * int(sim.get("compared_cycles") or 0)
        how = (f"activity from a zero-delay gate-level simulation of this routed netlist "
               f"(Verilator, ASAP7 cell models from the corner's Liberty) driven by the "
               f"port stimulus of {act_info['file']} scope {act_info['scope']} "
               f"({sim.get('cycles')} cycles, stimulus digest {sim.get('digest')}); "
               f"{metrics.get('activity_nets_annotated')}/{metrics.get('activity_nets_total')} "
               "driven nets annotated with their own toggle counts; outputs "
               + ("match the RTL on every compared cycle" if not bad_cycles else
                  f"differ from the RTL on {bad_cycles} of {sim.get('compared_cycles')} "
                  "cycles (first: " + ", ".join(
                      f"cycle {m['cycle']} {'/'.join(x['port'] for x in m['ports'])}"
                      for m in sim.get("mismatches", [])[:3]) + ")"
                  + (", within the replay tolerance" if evidence_ok else
                     ": NOT a measurement of this design"))
               + "; no glitch power (zero delay)")
    partial = cov < act_mod.ANNOTATED_MIN
    if partial:
        how += (f"; PARTIALLY annotated: coverage {cov:.3f} is below "
                f"{act_mod.ANNOTATED_MIN:g}, so this is not an activity-annotated number")
    estimated = partial or not evidence_ok
    note = (f"{how}; power_dyn_default_w is the same layout at default activity; "
            f"vector set {act_info['name']!r}")
    return metrics, estimated, evidence_ok, note


def _route_records(design: Design, entry: dict[str, Any], corner: platform.Corner, clk: float,
                   tools: dict[str, Any], mem: dict[str, Any], act_info: dict[str, Any] | None,
                   blackbox: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    t = entry["target"]
    a, checks = t["analysis"], t["checks"]
    fmax_val, how = best_fmax(entry)
    flops = entry.get("flop_memories")
    area = a["area_logic_um2"] + a["area_macro_um2"]
    params = _params(design, clk, corner.name)
    arts = [t["flow"]["workdir"]]
    mem_note = _mem_note(mem, flops)
    bb_note = ""
    if blackbox:
        from . import blackbox as bb_mod

        params = {**params, "blackbox": bb_mod.label(blackbox)}
        bb_note = "; " + bb_mod.note(blackbox)
    ok, why_bad = timing_verdict(a["wns_ps"], a["whs_ps"], checks.get("drc_violations"))
    cost = {
        "area_um2": round(area, 3), "area_logic_um2": round(a["area_logic_um2"], 3),
        "area_macro_um2": round(a["area_macro_um2"], 3) if a["macros"] else None,
        "area_flop_mem_um2": (flops or {}).get("area_um2"),
        "area_blackbox_stub_um2": (blackbox or {}).get("stub_area_um2"),
        "cells": int(a["cells"]), "seq_cells": int(a["seq_cells"]),
        "core_area_um2": round(a["core_area_um2"], 3),
        "utilization": round(area / a["core_area_um2"], 4) if a["core_area_um2"] else None,
        "wns_ps": round(a["wns_ps"], 2), "tns_ps": round(a["tns_ps"], 2),
        "whs_ps": round(a["whs_ps"], 2), "ths_ps": round(a["ths_ps"], 2),
        "fmax_mhz": fmax_val,
        "fmax_implied_mhz": reports.fmax_mhz(t["period_ps"], a["wns_ps"]),
        "drc_violations": checks["drc_violations"], "antenna_nets": checks["antenna_nets"],
        "hold_buffers": checks["hold_buffers"],
        # flow time from the ORFS stage logs, so a resumed run still reports it
        "seconds": round(sum(t["flow"]["stage_seconds"].values()), 1),
    }
    am, async_note = async_metrics(a)
    cost.update(am)
    common = (f"ORFS post-route, ASAP7 RVT {corner.lib} {corner.voltage_v:.2f} V "
              f"{corner.temperature_c} C, implemented at this corner; core utilization target "
              f"{t['utilization_target']:g} %, io delay {t['io_delay_pct']:g} x period; "
              f"OpenRCX parasitics; {len(t.get('route_failures', []))} routing failure(s) "
              f"retried at lower utilization; DRC {checks['drc_violations']}, antenna nets "
              f"{checks['antenna_nets']}; hold repaired at CTS with a "
              f"{t['hold_margin_ps']:g} ps margin"
              + "".join(f" (re-implemented: {h['whs_ps']:.2f} ps routed hold slack at a "
                        f"{h['hold_margin_ps']:g} ps margin)" for h in t.get("hold_failures", [])))
    bad = f"; {why_bad}" if why_bad else ""
    common += async_note
    if t["flow"].get("notes"):
        common += "; " + "; ".join(t["flow"]["notes"])
    if blackbox and blackbox.get("stub_area_um2") is not None:
        cost["area_um2"] = round(area - blackbox["stub_area_um2"], 3)
    recs = [records.make(design, tier="route_asic", metrics=cost, tools=tools, params=params,
                         estimated=bool(blackbox), ok=ok, artifacts=[*arts, a["paths_file"]],
                         note=f"{common}; fmax: {how}{bad}{mem_note}{_paths_note(a)}{bb_note}")]
    # Power depends on the traffic, so each power record names it as its workload (that
    # also keeps it apart from the area/timing record of the same point): the activity
    # source and the vector set, so a vs-baseline pair forms only between records of the
    # same source and vectors (params already carry corner and clock).
    recs.append(records.make(
        design, tier="route_asic", metrics=_power_metrics(a, bool(a["macros"])), tools=tools,
        params=params, estimated=True, ok=ok, artifacts=arts, workload="default-activity",
        note=f"{common}; DEFAULT activity (OpenSTA: 0.1 transitions per cycle on inputs, "
             "propagated); not from simulation, pass --activity for a measured number"
             + bad + mem_note + bb_note))
    for source, pa in (entry.get("power") or {}).items():
        if not pa.get("ok"):
            fail_metrics: dict[str, Any] = {}
            if act_info and act_info.get("cycles") is not None:
                fail_metrics["activity_cycles"] = act_info["cycles"]
            wl_name = (act_info or {}).get("name", "unknown")
            recs.append(records.make(
                design, tier="route_asic", metrics=fail_metrics, tools=tools, params=params,
                estimated=False, ok=False, workload=f"{source}:{wl_name}",
                artifacts=[*arts, *([pa["log"]] if pa.get("log") else [])],
                note=f"{common}; {source} activity analysis FAILED: "
                     f"{pa.get('error') or 'unknown error'}{bad}{mem_note}{bb_note}"))
            continue
        metrics, estimated, evidence_ok, how_act = _activity_record(source, pa, a, act_info)
        recs.append(records.make(
            design, tier="route_asic", metrics=metrics, tools=tools, params=params,
            estimated=estimated, ok=ok and evidence_ok, workload=f"{source}:{act_info['name']}",
            artifacts=[*arts, pa.get("log", "")],
            note=f"{common}; {how_act}{bad}{mem_note}{bb_note}"))
    pkg = _package_version()
    for r in recs:
        if isinstance(r.get("source"), dict):
            r["source"]["package"] = pkg
    return recs


__all__ = ["activity_plan", "analyze", "best_fmax", "flop_array_area", "power_analyses",
           "prepare_memories", "resolve", "route", "synth", "timing_verdict"]
