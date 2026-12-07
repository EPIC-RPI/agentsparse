"""Append the unit's evidence to ``results/records.jsonl`` (contract results.md):

- ``--sim REPORT.jsonl --workload NAME``: the full-size replay runs ``test_capture.py``
  wrote (``sim_rtl``, link ``behaviour``: bit-exact frames, cycles, cycles per frame);
- ``--vivado RESULT.json``: an out-of-context ``vivado.ooc`` result (``route_fpga`` or
  ``synth_fpga``, link ``cost``).

A dense run (K = 0, K >= N_IN or DENSE) is recorded as the ``baseline`` with the
candidate's K in its params when ``--stands-for K`` is given, so ``asp results
vs-baseline`` pairs it with that candidate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentsparse.flow.rtl import POWER_WORKLOAD, cost_metrics, power_metrics
from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.results import records

UNIT_DIR = Path(__file__).resolve().parents[2]


def _params(k: int, dense: int) -> dict:
    p = tkm.params()
    return {"N_IN": p["N_IN"], "N_OUT": p["N_OUT"], "K": k, "DENSE": dense}


def sim_records(report: Path, workload: str, stands_for: list[int]) -> list[dict]:
    out = []
    p, mp = tkm.params(), tkm.harness({})
    for line in report.read_text().splitlines():
        run = json.loads(line)
        k, dense = tkm.mode(tkm.cfg_user(run["K"], run["DENSE"], p), p)
        cols = p["N_IN"] if dense else k
        periods = run["periods"]
        metrics = {
            "bit_exact": bool(run["bit_exact"]), "vectors": run["frames"],
            "cycles": run["cycles"], "requests": run["requests"],
            "bytes_read": run["beats"] * mp["BEAT_BYTES"],
            "cycles_per_frame": (round(sum(periods) / len(periods), 1) if periods
                                 else run["cycles"], "cycles"),
            "cycles_per_frame_formula": (run["formula_period"], "cycles"),
        }
        memory = "ideal" if run["memory"] == "ideal" else "hbm-standin"
        note = (f"memory {memory}: " + ("every request accepted, beats 6 cycles after it, "
                "one per cycle; cycles equal model/tkm.py::call_cycles exactly"
                if memory == "ideal" else "17 requests outstanding, 86..94 cycles round "
                "trip, one beat per cycle (a req/rsp stand-in with the card port's "
                "calibrated constants, not the AXI model)") + f"; {cols} columns per frame")
        targets = stands_for if dense and stands_for else [None]
        for target in targets:
            prm = _params(target if target is not None else run["K"], int(dense))
            # results.md: the memory model a sim_rtl record ran on. These are the
            # testbench's own req/rsp models (tb/common.py::Memory), not harness presets.
            prm["memory"] = "tb-ideal" if memory == "ideal" else "tb-hbm-standin"
            out.append(records.record(
                UNIT_DIR, link="behaviour", tier="sim_rtl", metrics=metrics, params=prm,
                role="baseline" if dense else "candidate",
                variant=memory if not dense else f"dense+{memory}",
                workload=workload, tools={"verilator": "5", "cocotb": "2"}, note=note,
                artifacts=["tb/op_topk_matvec/test_capture.py"]))
    return out


def vivado_records(result: Path, variant: str | None, extra: str) -> list[dict]:
    """The area and timing record (no power: results.md 1.0) and, when the stage reported
    power, its companion power record (``workload`` names the activity source); both
    carry ``params.clk_mhz``, the clock the stage was timed at."""
    r = json.loads(result.read_text())
    stage = r.get("impl") or r.get("synth")
    tier = "route_fpga" if r.get("impl") else "synth_fpga"
    metrics = cost_metrics(stage, power=False)
    metrics["fmax_target_mhz"] = (r["clk_mhz"], "MHz")
    params = {**_params(704, 0), "clk_mhz": r["clk_mhz"]}
    common = {"ok": bool(r.get("ok")), "tools": {"vivado": r.get("vivado_version") or "2023.2"},
              "variant": variant, "artifacts": [str(Path(r["workdir"]).name)]}
    note = (f"out-of-context, {r['part']}, timing {r.get('timing')}; one build serves "
            "every K and the dense baseline (K, DENSE are per call)" + extra)
    out = [records.record(UNIT_DIR, link="cost", tier=tier, metrics=metrics, params=params,
                          note=note, **common)]
    power = power_metrics(stage)
    if power:
        out.append(records.record(
            UNIT_DIR, link="cost", tier=tier, metrics=power, params=params,
            workload=POWER_WORKLOAD, note=note + "; Vivado's default activity, not a "
            "measured workload", **common))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sim", type=Path)
    ap.add_argument("--workload", default="tinyllama-l10-down_proj")
    ap.add_argument("--stands-for", type=int, nargs="*", default=[])
    ap.add_argument("--vivado", type=Path)
    ap.add_argument("--variant", help="design variant label of the --vivado record")
    ap.add_argument("--note", default="", help="appended to the --vivado record's note")
    args = ap.parse_args()
    recs = []
    if args.sim:
        recs += sim_records(args.sim, args.workload, args.stands_for)
    if args.vivado:
        recs += vivado_records(args.vivado, args.variant, args.note and f"; {args.note}")
    for rec in recs:
        records.append(UNIT_DIR, rec)
        print(rec["id"], rec["tier"], rec["role"], rec["params"], rec.get("variant"))


if __name__ == "__main__":
    main()
