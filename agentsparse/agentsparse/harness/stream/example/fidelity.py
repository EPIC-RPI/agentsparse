"""Simulation over card for the stream example (``python -m
agentsparse.harness.stream.example.fidelity [--markdown]``): every card record paired with
the kernel simulation of the same unit, role and params, its port efficiency, unit-side
in-rate and first-in to first-out latency on both tiers, and the geometric mean of
sim / card per traffic class."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agentsparse import results

HERE = Path(__file__).parent


def _key(r: dict[str, Any]) -> tuple:
    # params.memory names the simulation's memory preset, not the point (results.md)
    params = {k: v for k, v in r["params"].items() if k not in results.MODEL_PARAMS}
    return (r["unit"], r["role"], json.dumps(params, sort_keys=True))


def _m(r: dict[str, Any], name: str) -> float:
    return r["metrics"][name]["value"]


def traffic_class(params: dict[str, Any]) -> str:
    if params["mode"] == "drain":
        return "drain"
    if params["mode"] == "throttled":
        return "throttled"
    if params.get("source_pattern"):
        return "gapped source"
    if params.get("frames", 1) > 1:
        return "frames"
    return "sink"


def pairs(study: str | Path = HERE) -> list[dict[str, Any]]:
    rows = results.active(results.load(study))
    sim = {_key(r): r for r in rows if r["tier"] == "sim_rtl" and r["link"] == "behaviour"}
    out = []
    for card in (r for r in rows if r["tier"] == "fpga" and r["link"] == "behaviour"):
        s = sim.get(_key(card))
        p = card["params"]
        knobs = {k: v for k, v in p.items() if k not in ("IN_W", "OUT_W", "BEAT_W", "kernel")}
        out.append({
            "unit": card["unit"], "role": card["role"], "params": knobs,
            "class": traffic_class(p), "bit_exact": bool(_m(card, "bit_exact")),
            "card_pe": _m(card, "port_efficiency"), "sim_pe": _m(s, "port_efficiency") if s
            else None, "card_in": _m(card, "in_beats_per_cycle"),
            "sim_in": _m(s, "in_beats_per_cycle") if s else None,
            "card_lat": _m(card, "latency_cycles"), "sim_lat": _m(s, "latency_cycles") if s
            else None, "card_cycles": _m(card, "cycles")})
    return out


def classes(ps: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for c in sorted({p["class"] for p in ps}):
        rs = [p["sim_pe"] / p["card_pe"] for p in ps if p["class"] == c and p["sim_pe"]]
        if rs:
            out[c] = {"n": len(rs), "geomean": math.exp(sum(map(math.log, rs)) / len(rs)),
                      "min": min(rs), "max": max(rs)}
    return out


def markdown(ps: list[dict[str, Any]]) -> str:
    rows = ["| unit | role | point | card | sim | sim / card | latency card / sim |",
            "|---|---|---|---|---|---|---|"]
    for p in ps:
        knobs = ", ".join(f"{k}={hex(v) if k == 'source_pattern' and v else v}"
                          for k, v in p["params"].items()
                          if not (k == "frames" and v == 1) and not (k == "source_pattern"
                                                                     and v == 0))
        sim = f"{p['sim_pe']:.3f}" if p["sim_pe"] is not None else "-"
        ratio = f"{p['sim_pe'] / p['card_pe']:.3f}" if p["sim_pe"] is not None else "-"
        lat = f"{p['card_lat']} / {p['sim_lat'] if p['sim_lat'] is not None else '-'}"
        rows.append(f"| {p['unit']} | {p['role']} | {knobs} | {p['card_pe']:.3f} | {sim} | "
                    f"{ratio} | {lat} |")
    rows += ["", "| class | pairs | sim / card geometric mean | range |", "|---|---|---|---|"]
    for c, v in classes(ps).items():
        rows.append(f"| {c} | {v['n']} | {v['geomean']:.3f} | {v['min']:.3f}-{v['max']:.3f} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    ps = pairs()
    print(json.dumps({"pairs": ps, "classes": classes(ps)}, indent=1) if args.json
          else markdown(ps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
