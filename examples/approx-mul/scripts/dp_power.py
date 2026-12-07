"""Datapath-scope ASAP7 power at gate-level activity on the layer-10 capture.

usage: python scripts/dp_power.py exact|k6|k8 [K]

K (exact only, default 6) is the point the exact baseline's records are labelled with, so
they pair with that candidate; a second label reuses the routed layout of the first.

`asp replay run` costs the datapath (replay_lanes + replay_reduce, no RAMs) at default
activity only and has no option to dump the core's simulation for power. This script
(adapted from the asic builder's scratch method):

1. runs the replay core's own testbench on the job the study's datapath-scope run used
   (`build/replay-param-dp/core/<job>/job.npz`, 512 activation rows of
   model.layers.10.mlp.down_proj), traced (the core holds the datapath as one
   `replay_datapath` instance, `u_datapath`);
2. routes the datapath alone (`asic.route`, TT, 300 MHz, the replay harness's own
   datapath sources) with `activity="gate"`: the routed netlist is simulated on the dump's
   port stimulus under `replay_core.u_datapath`.

Records go to the study with the params of the replay harness's datapath records
(`SCOPE: datapath`, K, CORR = 0 on both sides, exact as `baseline`), so
`asp asic pairs` / `vs-baseline` pair them. No framework file is edited.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from agentsparse import asic
from agentsparse.asic import activity
from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.replay import run as rp

ROOT = Path(__file__).resolve().parents[1]
# STUDY_BUILD: another root for the run outputs (default: the study's build/)
BUILD = Path(os.environ.get("STUDY_BUILD", ROOT / "build"))
JOBS = BUILD / "replay-param-dp" / "core"
# The core-simulation directory of each point in the datapath-scope run; its name ends in
# a digest of the core's sources, so it is found by its cell slug (the newest if several).
JOB = {"exact": "core_mul_exact_", "k6": "core_mul_or_sm_kc_K6_CORR0_",
       "k8": "core_mul_or_sm_kc_K8_CORR0_"}
OUT = BUILD / "dp-power"
WORKLOAD = "model.layers.10.mlp.down_proj"


def cell_for(which: str) -> cells.Cell:
    if which == "exact":
        return cells.load("mul_exact")
    return cells.load(ROOT / "cells" / "param" / "mul_or_sm_kc.toml",
                      {"K": int(which[1:]), "CORR": 0})


def main(which: str, label_k: str = "6") -> int:
    k = int(label_k) if which == "exact" else int(which[1:])
    cell = cell_for(which)
    work = OUT / which
    p, gen_dir = rp.gen(cell, OUT / "gen")
    run_dir = work / "core_sim"
    run_dir.mkdir(parents=True, exist_ok=True)
    jobs = sorted(JOBS.glob(JOB[which] + "*/job.npz"), key=lambda f: f.stat().st_mtime)
    if not jobs:
        raise SystemExit(f"no job of the datapath-scope run under {JOBS} ({JOB[which]}*)")
    print(f"job: {jobs[-1]}")
    shutil.copy(jobs[-1], run_dir / "job.npz")
    (run_dir / "params.json").write_text(json.dumps({**p, "CELL_PARAMS": cell.point}))
    srcs = rp.core_sources(cell, gen_dir)
    rtlcheck.write_makefile(
        run_dir, top="replay_core", sources=srcs, test_module="test_replay_core",
        test_dirs=[rp.TB_DIR / "replay_core"], include_dirs=rp.include_dirs(cell, gen_dir),
        env={"ASP_REPLAY_JOB": str(run_dir / "job.npz"),
             "ASP_REPLAY_PARAMS": str(run_dir / "params.json"),
             "ASP_TB_OUT": str(run_dir / "summary.json")})
    vcd = activity.cocotb_dump(run_dir)
    summ = json.loads((run_dir / "summary.json").read_text())
    print(f"core sim: {summ.get('vectors')} vectors, mismatches {summ.get('mismatches')}, "
          f"cycles {sum(summ.get('cycles', []))}")
    if summ.get("mismatches") != 0:
        return 1
    srcs, top, incs, dp_params = rp.scope_design(cell, "datapath", work / "asic", None,
                                                 asic=True)
    params = {"SCOPE": "datapath", "LANES": dp_params["LANES"], "ACC_W": dp_params["ACC_W"],
              "K": k, "CORR": 0}  # the replay harness's datapath params; asic adds clk_mhz
    design = asic.Design(sources=srcs, top=top, include_dirs=incs, unit=top,
                         variant=cell.name, harness="replay", study_name="approx-mul",
                         visibility="open", root=ROOT,
                         role="baseline" if which == "exact" else "candidate", params=params)
    res = asic.route(design, clk_mhz=300, corner="tt", activity="gate", activity_from=vcd,
                     activity_scope="replay_core.u_datapath", workload=WORKLOAD,
                     workdir=work / "asic", jobs=8)
    (work / "route.json").write_text(json.dumps(res, indent=2, default=str))
    for rec in res.get("records", []):
        m = {k: v["value"] for k, v in rec["metrics"].items()}
        print(rec["id"], rec.get("workload", "-"), "estimated" if rec["estimated"] else "",
              "ok" if rec["ok"] else "NOT OK",
              {k: m[k] for k in m if k.startswith(("power_dyn", "area_um2", "wns", "whs",
                                                   "activity_cov", "gate_"))})
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
