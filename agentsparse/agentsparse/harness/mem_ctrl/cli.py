"""``asp harness sim`` in a mem-ctrl study (called from ``agentsparse/harness/cli.py``).

A points file is a JSON list of runs: ``{"unit": <memory-path unit in front>, "point":
{...}, "job_ref": ..., "slot_cfg": n, "port": "u280" | "full"}``. Every point runs twice
at the same params: with the study's read-slot unit (``[harness] unit``; without one, the
reference unit ``mc_rd_mask``) as ``candidate``, and with the slot's pass-through
``mc_rd_pass`` as ``baseline``, so ``asp results vs-baseline`` reads unit over baseline.
``--set`` takes the controller's parameters (``TIMING``, ``SCHED``, ``QUEUE_DEPTH``,
``ADDR_MAP``, ...). Records go to the study (tier ``sim_rtl``, harness ``mem-ctrl``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentsparse import study as _study

from . import records, starter
from .model import config
from .sim.run import simulate

REFERENCE_UNIT = "mc_rd_mask"
BASELINE = "mc_rd_pass"


def sim(args: argparse.Namespace, root: Path | None) -> int:
    slot = starter.study_slot(root)
    pts_file = (args.points or slot.get("points")
                or str(Path(__file__).parent / "example" / "points_slot.json"))
    pts: list[dict[str, Any]] = json.loads(Path(pts_file).read_text())
    sets = _study.parse_sets(args.set)
    unknown = sorted(set(sets) - set(config.PARAMS))
    if unknown:
        raise SystemExit(f"--set {unknown}: not a mem-ctrl parameter "
                         f"({', '.join(sorted(config.PARAMS))})")
    cand = slot.get("unit") or REFERENCE_UNIT
    from agentsparse.harness import cli as hcli

    sb = hcli.sim_build_dir(args, root, "mem-ctrl")
    build = sb.run
    runs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    ok = True
    for unit in dict.fromkeys(p["unit"] for p in pts):
        jobs = [dict(p, rd_golden=slot.get("golden")) for p in pts if p["unit"] == unit]
        for role, rd in (("candidate", cand), ("baseline", BASELINE)):
            over = {**sets, "UNIT": unit, "RD_SLOT": rd}
            js = jobs if role == "candidate" else [dict(j, rd_golden=None) for j in jobs]
            out = simulate(js, overrides=over, build_dir=build / f"{unit}_{rd}",
                           extra_sources=hcli.with_sources(
                               slot.get("sources", []), getattr(args, "src", None))
                           if role == "candidate" else [])
            if out.get("ok") is None:
                print(f"skipped: {out.get('skipped')}")
                return 0
            ok &= bool(out["ok"])
            if not out["ok"] and not out["results"]:
                from agentsparse.flow.regress import missing_module_hint

                tail = out["verdict"].get("log_tail", out["verdict"].get("error", ""))
                print(tail)
                print(missing_module_hint(str(tail or "")))
            for res in out["results"]:
                runs.append((role, res, out["params"]))
                print(f"{rd:<14} {role:<10} bit_exact={res['bit_exact']!s:<5} "
                      f"cycles={res['cycles']:<8} port_eff={res['port_efficiency']:.3f} "
                      f"lat_mean={res['latency']['mean']:.1f} {unit} {json.dumps(res['point'])}")
    if not args.no_record and root is not None and runs:
        for role, res, p in runs:
            unit = cand if role == "candidate" else BASELINE
            records.record_run(root, res, p, role=role, unit=unit,
                               tools={"harness": "mem-ctrl"},
                               note=f"read slot {unit} behind {res['unit']}")
        print(f"{len(runs)} records appended to {root / 'results' / 'records.jsonl'}")
    hcli.finish_sim_build(sb, ok)
    return 0 if ok else 1


def init(sd: Path, unit: str | None) -> int:
    st = _study.load(sd)
    import re

    name = unit or re.sub(r"[^a-z0-9_]", "_", st.name.lower())
    out = starter.init(sd, name)
    for path in out["written"]:
        print(f"wrote {path}")
    for path in out["kept"]:
        print(f"kept  {path} (exists)")
    print(f"next: asp harness sim   (read-slot unit {name} against {BASELINE}, behind "
          "memory-path units, against the DRAM model)")
    return 0
