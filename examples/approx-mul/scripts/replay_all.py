"""Every variant cell through the replay harness, with the exact baseline once.

usage: python scripts/replay_all.py [THROUGH | --only=STEP] [--build=DIR] [--scopes=S,S]
       [CELL ...]
       (THROUGH default: asic; --only=asic runs the ASAP7 pre-layout step alone, at the
       harness's default corner, TT; --build default: build/replay; --scopes default:
       cell,core; --scopes=core costs the core alone, the scope that holds the package's
       replay datapath, when only that changed)

A CELL is a generated variant (cells/gen/<name>.toml) or a library cell by name
(`mul_trunc6`). Cost scopes: cell and core (the scopes of the 2026-11-20 run; the datapath
scope is costed with the parameterised cells).

`asp replay run --cell` takes one cell per call and reruns the baseline each time; the
package's Python entry point takes a list, so this script calls it (replay README,
"Entry point"). Records go to results/records.jsonl.
"""

from __future__ import annotations

import sys
from pathlib import Path

from agentsparse.harness.replay.run import run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import or_cells  # noqa: E402

args = sys.argv[1:]
only = next((a.split("=", 1)[1] for a in args if a.startswith("--only=")), None)
build = next((Path(a.split("=", 1)[1]) for a in args if a.startswith("--build=")),
             ROOT / "build" / "replay")
scopes = next((tuple(a.split("=", 1)[1].split(",")) for a in args
               if a.startswith("--scopes=")), ("cell", "core"))
args = [a for a in args if not a.startswith(("--only=", "--build=", "--scopes="))]
through = args.pop(0) if args and only is None else "asic"  # ignored with --only
names = args or [v["name"] for v in or_cells.VARIANTS]
cells = [p if (p := ROOT / "cells" / "gen" / f"{n}.toml").is_file() else n for n in names]
out = run(cells, ROOT / "captures" / "model.layers.10.mlp.down_proj",
          build_dir=build, study_dir=ROOT, samples=8, n=1024, m=64,
          through=through, only=only, clk_mhz=300, scopes=scopes)
for name, steps in out["cells"].items():
    for step, res in steps.items():
        if isinstance(res, dict) and res.get("ok") is False:
            print(f"{name} {step}: FAILED {res.get('error', '')} {res.get('errors', '')}")
        elif isinstance(res, dict) and res.get("ok") is None and "skipped" in res:
            print(f"{name} {step}: skipped ({res['skipped']})")
print("ok" if out["ok"] else "NOT ok", len(out["records"]), "records")
sys.exit(0 if out["ok"] else 1)
