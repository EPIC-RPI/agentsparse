"""Place and route for chosen cells: Vivado out of context (route_fpga) and ASAP7 OpenROAD
post-route (route_asic), cell alone and 16-lane replay core, next to the exact baseline.

usage: python scripts/route_all.py fpga|asic [cell|core] CELL ...   (mul_exact is always added)

`asp replay run` stops at synthesis (Vivado synth_design, yosys + OpenSTA); this script
takes the same sources the replay harness builds (the cell between registers, the core with
the cell in its slot) to the routed tiers through the package's own entry points
(`hwtools.vivado.ooc(impl=True)`, `asic.route` with a Design carrying the study's fields).
Records use the replay harness's params, so they pair with its synthesis records: the
scope's params plus the cell's recorded point (`run.recorded_point`: K, C and FORM of a
generated cell), and the exact baseline is recorded once per candidate point it stands for,
as `asp replay run` writes it (harness.md, "Cell parameters"). FPGA records follow the
harness's timing rule (`run.fpga_timing`: timing missed is `ok: false`).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agentsparse import asic, results
from agentsparse.asic import memory as asic_memory
from agentsparse.asic.design import Design
from agentsparse.harness import cells
from agentsparse.harness.replay import run as rp
from agentsparse.hwtools import vivado

ROOT = Path(__file__).resolve().parents[1]
# STUDY_BUILD: another root for the run outputs (default: the study's build/)
BUILD = Path(os.environ.get("STUDY_BUILD", ROOT / "build")) / "route"
CLK_MHZ = 300.0


def resolve(name: str) -> cells.Cell:
    toml = ROOT / "cells" / "gen" / f"{name}.toml"
    return cells.load(toml if toml.is_file() else name)


def role(c: cells.Cell) -> str:
    return "baseline" if c.name == c.baseline else "candidate"


def core_params(p: dict[str, Any]) -> dict[str, Any]:
    return {"SCOPE": "core", "LANES": p["LANES"], "ACC_W": p["ACC_W"], "ACT_AW": p["ACT_AW"],
            "WT_AW": p["WT_AW"], "RES_AW": p["RES_AW"]}  # asic.route adds clk_mhz


def cell_params() -> dict[str, Any]:
    return {"SCOPE": "cell", "OP": "mul", "W": 8}  # asic.route adds clk_mhz


def points(c: cells.Cell, todo: list[cells.Cell]) -> list[dict[str, Any]]:
    """The cell points ``c``'s records are written at: its own, or for the baseline every
    candidate's (deduplicated)."""
    if role(c) == "candidate":
        return [rp.recorded_point(c)]
    out: list[dict[str, Any]] = []
    for o in todo:
        if role(o) == "candidate" and rp.recorded_point(o) not in out:
            out.append(rp.recorded_point(o))
    return out or [rp.recorded_point(c)]


def stand_note(pts: list[dict[str, Any]]) -> str:
    return (f"; the baseline, recorded once per candidate point ({len(pts)})"
            if len(pts) > 1 else "")


def fpga_one(c: cells.Cell, scope: str, pts: list[dict[str, Any]]) -> None:
    if scope == "cell":
        work = BUILD / f"vivado_cell_{c.name}"
        srcs = [c.sv, rp.cell_ooc_wrapper(c, work / "src")]
        res = vivado.ooc(srcs, f"{c.name}_ooc", "clk", CLK_MHZ, impl=True, workdir=work)
        params, unit = cell_params(), c.name
    else:
        p, gen = rp.gen(c, BUILD)
        res = vivado.ooc(rp.core_sources(c, gen), "replay_core", "clk", CLK_MHZ, impl=True,
                         include_dirs=[gen], workdir=BUILD / f"vivado_core_{c.name}")
        params, unit = core_params(p), "replay_core"
    ok = bool(res.get("ok"))
    met, timing = rp.fpga_timing(res.get("impl") or {}, CLK_MHZ, routed=True) if ok else (
        False, "")
    metrics: dict[str, Any] = {}
    if ok:
        s = res["impl"]
        u = s["utilization"]
        metrics = {"lut": u["lut"], "ff": u["ff"], "dsp": u["dsp"],
                   "carry8": (u.get("carry8", 0), "count"), "wns_ns": s["wns_ns"],
                   "route_ok": bool(s.get("route_ok")),
                   "logic_levels": ((s.get("critical_path") or {}).get("logic_levels"),
                                    "count")}
        if s.get("dynamic_power_w") is not None:
            metrics["power_dyn_w"] = (s["dynamic_power_w"], "W")
    for pt in pts:
        rec = results.record(ROOT, link="cost", tier="route_fpga", unit=unit, variant=c.name,
                             role=role(c), ok=ok and met, params={**params, **pt},
                             metrics=metrics, tools={"vivado": str(res.get("vivado_version"))},
                             artifacts=[res.get("workdir", "")],
                             note="out of context, placed and routed"
                             + ("; cell between input and output registers" if scope == "cell"
                                else "") + timing + stand_note(pts)
                             + ("" if ok else f"; FAILED {res.get('errors')}"))
        results.append(ROOT, rec)
    print(f"route_fpga {scope} {c.name} x{len(pts)}: ok={ok and met} {metrics}")


def asic_one(c: cells.Cell, scope: str, pts: list[dict[str, Any]]) -> None:
    if scope == "cell":
        work = BUILD / f"asap7_cell_{c.name}"
        srcs = [c.sv, rp.cell_ooc_wrapper(c, work / "src")]
        d = Design(sources=srcs, top=f"{c.name}_ooc", params=cell_params(), unit=c.name,
                   study_name="approx-mul", harness="replay", variant=c.name, role=role(c),
                   root=ROOT)
    else:
        p, gen = rp.gen(c, BUILD, rp.ASIC_CORE_OVERRIDES)
        work = BUILD / f"asap7_core_{c.name}"
        d = Design(sources=rp.core_sources(c, gen), top="replay_core", include_dirs=[gen],
                   params=core_params(p), unit="replay_core", study_name="approx-mul",
                   harness="replay", variant=c.name, role=role(c), root=ROOT)
    # Framework bug worked around here (friction log): the harness library's asp_ram_sdp
    # (ports clk, wr_en, wr_addr, wr_data, rd_addr, rd_data) has no rd_en, and asic.route
    # runs its FakeRAM port check even with memory_mode="flops", so any design holding the
    # library RAM is refused ("lack ['rd_en']"). The core's small RAMs are routed as flops,
    # as the pre-layout tier maps them, with the macro-only port check switched off.
    if scope == "core":
        asic_memory.check_ports = lambda ports: None
    res = asic.route(d, clk_mhz=CLK_MHZ, corner="tt", workdir=work, jobs=8,
                     memory_mode="flops" if scope == "core" else "macro",
                     write_records=False)
    print(f"route_asic {scope} {c.name} x{len(pts)}: ok={res.get('ok')} "
          f"{res.get('error', '')}")
    rec = rp.Recorder(study_dir=ROOT)
    for b in res.get("records", []):
        for pt in pts:
            rec.add_built(b, params={**b["params"], **pt}, variant=c.name, role=role(c),
                          note=(b.get("note") or "") + stand_note(pts))
        print("   ", {k: v["value"] for k, v in b["metrics"].items()})


def main(kind: str, names: list[str]) -> None:
    scopes = ("cell", "core")
    if names and names[0] in scopes:  # optional first argument: only this scope
        scopes, names = (names[0],), names[1:]
    todo = [resolve(n) for n in ["mul_exact", *names]]
    for c in todo:
        problems = cells.check(c)
        if problems:
            raise SystemExit(f"drift check: {problems}")
    jobs = [(c, s) for c in todo for s in scopes]
    fn = fpga_one if kind == "fpga" else asic_one
    with ThreadPoolExecutor(2) as pool:  # two Vivado or two OpenROAD jobs at once
        for f in [pool.submit(fn, c, s, points(c, todo)) for c, s in jobs]:
            f.result()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
