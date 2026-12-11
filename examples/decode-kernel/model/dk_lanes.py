"""Weight lanes against attention engines at l1b (derived numbers for the project lead's choice of a
1B configuration; ``docs``-free: prints a Markdown table).

For ``P`` in 22, 20, 18, 16 weight lanes and ``E`` in 2, 1 engines, at 4k, 16k and 64k,
sparse (B70, ``u4lv``) and dense: the token's time split and tokens a second. The memory
plan ``hw/layout/memplan_l1b.toml`` is re-placed for each ``P`` (weights ``HBM[0:P-1]``,
``sba`` ``HBM[P]``, ``sbb`` ``HBM[P+1]``, K/V ``HBM[P+2:P+9]``) and run by ``asp memplan``
(its weights, attention and embed phases, one after another). Two terms the plan does not
have are added here (contract 3.6's cycle budget, estimates): the serial element-wise work
and the phase barriers, with ``d_had``'s tail as ``dk-elem`` measured it.

    python model/dk_lanes.py            (environment agentsparse: asp on PATH or beside python)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "hw" / "layout" / "memplan_l1b.toml"
ASP = str(Path(sys.executable).with_name("asp"))
CLK = 300e6
L = 16
# contract 3.6 cycle budget (estimates, P-independent): serial element work 69,696 cycles a
# token with d_had at 512 a layer, and 66 barriers of about 140 cycles (9,240)
ELEM_SERIAL, BARRIERS, HAD_EST = 69_696, 9_240, 512
# dk-elem the study's design log, d_had's tail after the last input word at n = 8,192 (measured
# on the generated RTL: 1,131 at HAD_SHARE 2, 2,160 at 4; 8 "about 4,200" by its rule)
HAD_TAIL = {2: 1_131, 4: 2_160, 8: 4_200}


def element_cycles(share: int = 2) -> int:
    return ELEM_SERIAL + BARRIERS + L * (HAD_TAIL[share] - HAD_EST)


def plan_for(P: int) -> str:
    t = PLAN.read_text()
    t = re.sub(r"^P = 22$", f"P = {P}", t, flags=re.M)
    for a, b in (("HBM[0:21]", f"HBM[0:{P - 1}]"), ("HBM[24:31]", f"HBM[{P + 2}:{P + 9}]"),
                 ("HBM[22]", f"HBM[{P}]"), ("HBM[23]", f"HBM[{P + 1}]")):
        t = t.replace(f'"{a}"', f'"{b}"')
    return t


def point(plan: Path, ctx: int, attn: str, E: int) -> dict:
    out = subprocess.run([ASP, "memplan", str(plan), "--set", f"ctx={ctx}", "--set",
                          f"attn={attn}", "--set", f"n_attn={E}", "--json"],
                         capture_output=True, text=True, check=True).stdout
    p = json.loads(out)[0]
    assert p["ok"], p["refusals"]
    ph = {x["phase"]: x for x in p["phases"]}
    kv = max(t["seconds"] for t in ph["attention"]["terms"] if t["term"] == "master")
    eng = max(t["seconds"] for t in ph["attention"]["terms"] if t["term"] != "master")
    return {"weights": ph["weights"]["seconds"], "engine": eng, "kv": kv,
            "attention": ph["attention"]["seconds"], "embed": ph["embed"]["seconds"],
            "plan": p["token_seconds"]}


def main() -> int:
    el = element_cycles(2) / CLK
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for P in (22, 20, 18, 16):
            f = Path(d) / f"memplan_P{P}.toml"
            f.write_text(plan_for(P))
            for E in (2, 1):
                for attn in ("sparse", "dense"):
                    for ctx in (4096, 16384, 65536):
                        r = point(f, ctx, attn, E)
                        tot = r["plan"] + el
                        rows.append((P, E, attn, ctx, r, tot))
    ms = 1e3
    print(f"element tasks and barriers (estimate, HAD_SHARE 2): {element_cycles(2):,} cycles, "
          f"{el * ms:.3f} ms a token; HAD_SHARE 4: +{element_cycles(4) - element_cycles(2):,} "
          f"cycles, 8: +{element_cycles(8) - element_cycles(2):,}\n")
    print("| P | E | attn | ctx | weights ms | attention ms (engine; K/V read) | embed ms | "
          "element ms | token ms | tok/s | tok/s plan only | tok/s HAD 4 | tok/s HAD 8 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for P, E, attn, ctx, r, tot in rows:
        h4 = tot + (element_cycles(4) - element_cycles(2)) / CLK
        h8 = tot + (element_cycles(8) - element_cycles(2)) / CLK
        print(f"| {P} | {E} | {attn} | {ctx // 1024}k | {r['weights'] * ms:.3f} | "
              f"{r['attention'] * ms:.3f} ({r['engine'] * ms:.3f}; {r['kv'] * ms:.3f}) | "
              f"{r['embed'] * ms:.3f} | {el * ms:.3f} | {tot * ms:.3f} | {1 / tot:.1f} | "
              f"{1 / r['plan']:.1f} | {1 / h4:.1f} | {1 / h8:.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
