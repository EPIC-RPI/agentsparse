"""Weight traffic of one input vector at the landing spot, as model-tier behaviour records.

The landing spot (brief: a compute block next to weight memory) reads, per input vector,
one weight column of ROWS int8 bytes per kept activation, stored column-major (contract
assumption, provisional). For each K this script writes a candidate record (variant
hist-threshold) and a baseline record (variant dense, every column) with the same params,
so `asp project request_pricing` (scripts/project.sh) can pair them:

- columns_read: from the golden model on every vector of the real layer-10 capture;
- requests, beats_per_request: one column split into bursts of the memory-port profile
  (`agentsparse.estimators.hbm_pricing.PROFILES`, default axi3_hbm_pc_256);
- preamble_cycles: copied from the measured sim_rtl record of the same K (cycles from
  start to the first column request), cited in `artifacts`.

Run from the study root:
  python scripts/record_traffic.py captures/k704/model.layers.10.mlp.down_proj 704 1056 1408
(the Python of the environment the agentsparse package is installed in).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from agentsparse import bridge, results
from agentsparse.estimators import hbm_pricing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from topk_matvec import N_IN, W_W, topk_select

HF_CONFIG = ROOT / "data/tinyllama-1.1b-chat-v1.0.config.json"  # the model's config.json
PROFILE = "axi3_hbm_pc_256"


def _sim_record(rows: list[dict], k: int, dense: int, role: str = "candidate"
                ) -> dict | None:
    """Latest ok sim_rtl record of the top at N_IN with this K and DENSE in ``role``,
    carrying preamble_cycles. The dense baseline of study.toml [baseline] is recorded at
    the candidate's K and DENSE = 0 with role baseline (results 0.4); older baseline
    records are the DENSE = 1, K = N_IN point."""
    hits = [r for r in results.active(rows) if r["link"] == "function"
            and r["tier"] == "sim_rtl" and r["unit"] == "topk_matvec" and r["ok"]
            and "preamble_cycles" in r["metrics"] and r["role"] == role
            and r["params"].get("N_IN") == N_IN and r["params"].get("DENSE") == dense
            and r["params"].get("K") == k]
    return hits[-1] if hits else None


def main(capture: str, ks: list[int]) -> int:
    cap = bridge.load(capture)
    x_all = np.asarray(cap.arrays["input_int"], dtype=np.int64)
    rows_out = json.loads(HF_CONFIG.read_text())["hidden_size"]  # down_proj outputs
    prof = hbm_pricing.PROFILES[PROFILE]
    col_bytes = rows_out * W_W // 8
    col_beats = math.ceil(col_bytes / prof["beat_bytes"])
    req_per_col = math.ceil(col_beats / prof["max_burst_beats"])
    bpr = col_beats / req_per_col
    existing = results.load(ROOT)
    workload = f"{cap.manifest['model']}:{Path(capture).name}:{len(x_all)}vec"
    for k in ks:
        cols = float(np.mean([len(topk_select(x, k)[0]) for x in x_all]))
        cand_sim = _sim_record(existing, k, 0)
        base_sim = (_sim_record(existing, k, 0, "baseline")
                    or _sim_record(existing, N_IN, 1, "candidate"))
        params = {"K": k, "N_IN": N_IN, "ROWS": rows_out}
        for role, variant, ncols, sim in (("candidate", "hist-threshold", cols, cand_sim),
                                          ("baseline", "dense", float(N_IN), base_sim)):
            metrics = {
                "columns_read": (ncols, "count"),
                "column_fraction": (ncols / N_IN, "fraction"),
                "bytes_read": ncols * col_bytes,
                "requests": ncols * req_per_col,
                "beats_per_request": (bpr, "beats"),
            }
            arts = [str(Path(capture).with_suffix(".capture.json"))]
            if sim is not None:
                metrics["preamble_cycles"] = (sim["metrics"]["preamble_cycles"]["value"],
                                              "cycles")
                arts.append(f"record:{sim['id']}")
            rec = results.record(
                ROOT, link="behaviour", tier="model", role=role, variant=variant,
                params=params, workload=workload, metrics=metrics, artifacts=arts,
                tools={"model": "model/topk_matvec.py::topk_select",
                       "profile": PROFILE, "script": "scripts/record_traffic.py"},
                note=(f"one input vector; {rows_out}-byte int8 columns, column-major, "
                      f"{req_per_col} x {bpr:g}-beat requests per column ({PROFILE}); "
                      "preamble_cycles from the cited sim_rtl record"
                      + ("" if sim is not None else " (none recorded at this K)")))
            results.append(ROOT, rec)
            print(f"K={k} {role:9s} cols {ncols:.1f} requests {ncols * req_per_col:.0f} "
                  f"preamble {metrics.get('preamble_cycles', ('-',))[0]}  {rec['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], [int(a) for a in sys.argv[2:]]))
