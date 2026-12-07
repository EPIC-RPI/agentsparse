"""Cost of the model controller: Vivado out-of-context synthesis (``synth_fpga``), ASAP7
pre-layout (``synth_asic``: ORFS synthesis + OpenSTA, the routed flow's first stage) and
ASAP7 post-route (``route_asic``: OpenROAD) of ``mc_top`` with the read slot's
pass-through (``role: baseline``, variant ``mc_rd_pass``) and with a unit in the slot
(``role: candidate``, variant = the unit), at the same params, so a study reports the
unit's cost relative to the controller it joins (``asp results vs-baseline --metric lut``).

    python -m agentsparse.harness.mem_ctrl.cost [--slot mc_rd_mask] [--depth 16 32 64 128]
        [--tier synth_fpga synth_asic route_asic] [--corner both] [--fpga-mhz 300]
        [--asic-mhz 900]

The controller's clock is the DRAM command clock (1:1; 900 MHz for the U280 set): the
ASAP7 target. The FPGA number is taken at the card's 300 MHz kernel clock. Pre-layout has
zero wire parasitics. The return buffer (``asp_ram_sdp``) is a FakeRAM macro in ASAP7 and
block RAM on the FPGA. Vivado runs hold a slot of the host's vendor pool, ASAP7 runs a
slot of the asic pool (``agentsparse.hwtools.slots``); at most two of each run at once.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agentsparse.hwtools import slots, synth
from agentsparse.hwtools.site import tool_path

from . import records
from .model import config
from .sim.run import sources

HERE = Path(__file__).resolve().parent


def _design(overrides: dict[str, Any], work: Path) -> tuple[list[Path], list[Path], dict]:
    gen = config.emit(work / "gen", overrides).parent
    p = config.params(overrides)
    return sources(p), [gen], p


def fpga(overrides: dict[str, Any], work: Path, mhz: float) -> dict[str, Any]:
    if tool_path("vivado") is None:
        return {"ok": None, "skipped": "vivado not found"}
    srcs, incs, p = _design(overrides, work)
    out = synth.vivado_ooc(srcs, "mc_top", "clk", mhz, include_dirs=incs,
                           workdir=work / "vivado")
    out["params"] = p
    return out


def asic(overrides: dict[str, Any], work: Path, mhz: float, *, route: bool,
         corner: str) -> dict[str, Any]:
    """ORFS pre-layout (``route=False``) or post-route at each corner; the records the
    flow made (not written) are returned under ``records``."""
    from agentsparse import asic as asic_mod

    srcs, incs, p = _design(overrides, work)
    design = asic_mod.explicit(srcs, "mc_top", include_dirs=incs, params={}, unit="mc_top")
    if route:  # route holds an asic-pool slot itself
        out = asic_mod.route(design, clk_mhz=mhz, corner=corner, workdir=work / "orfs",
                             write_records=False, jobs=8)
    else:
        with slots.vendor_slot("orfs synth", pool="asic"):
            out = asic_mod.synth(design, clk_mhz=mhz, corner=corner, workdir=work / "orfs",
                                 write_records=False, jobs=8)
    out["params"] = p
    if out.get("skipped"):
        return {"ok": None, "skipped": out.get("error")}
    return out


def _fpga_metrics(out: dict[str, Any]) -> dict[str, Any]:
    s = out.get("synth") or out
    u = s["utilization"]
    m = {"lut": u["lut"], "ff": u["ff"], "dsp": u["dsp"], "bram_tiles": u["bram_tiles"],
         "lut_as_memory": (u.get("lut_as_memory", 0), "count"), "wns_ns": s["wns_ns"]}
    # The slack-implied fmax exists only while the achieved period (target - WNS) is
    # positive; a WNS at or beyond the period gives no fmax rather than a negative one.
    period = 1000.0 / out["clk_mhz"] - s["wns_ns"]
    if period > 0:
        m["fmax_mhz"] = (round(1000.0 / period, 1), "MHz")
    return m


def run(slot: str, depths: list[int], tiers: list[str], build: Path, fpga_mhz: float,
        asic_mhz: float, corner: str, study: Path | None, base: dict[str, Any],
        keep: bool = False) -> list[dict[str, Any]]:
    jobs = [(t, rd, q) for q in depths for t in tiers for rd in ("mc_rd_pass", slot)
            if not (t == "route_asic" and rd != "mc_rd_pass" and slot == "mc_rd_pass")]

    def one(job: tuple[str, str, int]) -> tuple[str, str, int, dict[str, Any]]:
        tier, rd, q = job
        over = {**base, "QUEUE_DEPTH": q, "RD_SLOT": rd}
        work = build / f"{tier}_{rd}_q{q}"
        if tier == "synth_fpga":
            res = fpga(over, work, fpga_mhz)
        else:
            res = asic(over, work, asic_mhz, route=tier == "route_asic", corner=corner)
        return tier, rd, q, res

    vivado = [j for j in jobs if j[0] == "synth_fpga"]
    orfs = [j for j in jobs if j[0] != "synth_fpga"]
    with ThreadPoolExecutor(2) as ex_v, ThreadPoolExecutor(2) as ex_a:  # 2 + 2 at most
        futures = [ex_v.submit(one, j) for j in vivado] + [ex_a.submit(one, j) for j in orfs]
        outs = [f.result() for f in futures]
    recs = []
    for tier, rd, q, res in outs:
        if res.get("ok") is None:
            print(f"{tier} {rd} q{q}: skipped ({res.get('skipped')})")
            continue
        p = res["params"]
        params = {k: p[k] for k in records.CONTROLLER_KEYS if k not in ("PORT_LIMIT",
                                                                         "PORT_DELAY")}
        params["RETURN_DEPTH"] = p["RET_DEPTH"]
        role = "baseline" if rd == "mc_rd_pass" else "candidate"
        if tier == "synth_fpga":
            if res.get("ok"):
                metrics = _fpga_metrics(res)
                print(f"{tier} {rd} q{q}: {metrics}")
                recs.append(_record(study, tier, metrics, params | {"clk_mhz": fpga_mhz}, rd,
                                    role, bool(res.get("timing_met")),
                                    {"vivado": str(res.get("vivado_version") or "unknown")},
                                    "Vivado out-of-context synthesis", p))
            else:
                print(f"{tier} {rd} q{q}: failed {res.get('error')}")
        else:
            for r in res.get("records", []):
                if r.get("link") != "cost" or "area_um2" not in r["metrics"]:
                    continue  # power records of a route: not part of this table
                m = {k: v for k, v in r["metrics"].items() if v is not None}
                prm = params | {"clk_mhz": asic_mhz, "corner": r["params"].get("corner")}
                print(f"{tier} {rd} q{q} {prm['corner']}: area {m['area_um2']['value']} um2, "
                      f"WNS {m['wns_ps']['value']} ps, fmax {m['fmax_mhz']['value']} MHz")
                recs.append(_record(study, tier, m, prm, rd, role, bool(r["ok"]), r["tools"],
                                    r["note"].split(";")[0], p))
        if not keep:
            shutil.rmtree(build / f"{tier}_{rd}_q{q}", ignore_errors=True)
    return [r for r in recs if r]


def _record(study: Path | None, tier: str, metrics: dict[str, Any], params: dict[str, Any],
            rd: str, role: str, ok: bool, tools: dict[str, Any], how: str,
            p: dict[str, Any]) -> dict[str, Any] | None:
    if study is None:
        return None
    return records.record_cost(
        study, tier=tier, metrics=metrics, tools={k: str(v) for k, v in tools.items()},
        params=params, unit="mc_top", role=role, variant=rd,
        estimated=tier != "route_asic", ok=ok,
        note=(f"the model controller (mem-ctrl, ours) with {rd} in the read slot, pipelined "
              f"scheduler; {how}; " + ("" if ok else "timing NOT met; ")
              + records.model_note(p)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--slot", default="mc_rd_mask")
    ap.add_argument("--depth", type=int, nargs="*", default=[64])
    ap.add_argument("--tier", nargs="*", default=["synth_fpga", "synth_asic"])
    ap.add_argument("--corner", default="both")
    ap.add_argument("--fpga-mhz", type=float, default=300.0)
    ap.add_argument("--asic-mhz", type=float, default=900.0)
    ap.add_argument("--timing", default="hbm2_u280")
    ap.add_argument("--build-dir", default=str(HERE.parents[2] / "build" / "mc_cost"))
    ap.add_argument("--study", default=str(HERE / "example"))
    ap.add_argument("--keep", action="store_true", help="keep the build directories")
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)
    run(args.slot, args.depth, args.tier, Path(args.build_dir), args.fpga_mhz, args.asic_mhz,
        args.corner, None if args.no_record else Path(args.study),
        {"TIMING": args.timing}, keep=args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
