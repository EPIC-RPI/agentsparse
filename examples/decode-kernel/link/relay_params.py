#!/usr/bin/env python3
"""Turn named channels of a generated TAPA top into TAPA's own `relay_station` (register
slices, a project note). The channels and their levels are the graph
generator's `RELAY` (hw/tapa/gen_dk_top.py); an array channel `name` covers `name_0`,
`name_1`, ... A channel that is already a relay (AutoBridge's, across a floorplan boundary)
keeps it, at the larger of the two levels. The ports of `fifo` and `relay_station` are the
same, so only the module name and the parameter list change.

Run it on a work directory after `tapa compile` and before `asp export pack` (hdl/ is what
is packed), and again on the work directory `asp floorplan apply` writes. Idempotent.

    python link/relay_params.py WORK [--top dk_top]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hw" / "tapa"))


def patch(text: str, relay: dict[str, int]) -> tuple[str, list[str]]:
    done: list[str] = []

    def want(name: str) -> int | None:
        if name in relay:
            return relay[name]
        m = re.fullmatch(r"(\w+)_\d+", name)
        return relay.get(m.group(1)) if m else None

    def one(m: re.Match) -> str:
        kind, params, name = m.group(1), m.group(2), m.group(3)
        lv = want(name)
        if lv is None:
            return m.group(0)
        if kind == "relay_station":
            old = re.search(r"\.LEVEL\((\d+)\)", params)
            cur = int(old.group(1)) if old else 2
            if cur >= lv:
                done.append(f"{name} (relay, LEVEL {cur} kept)")
                return m.group(0)
            params = re.sub(r"\.LEVEL\(\d+\)", f".LEVEL({lv})", params)
        else:
            params = params.rstrip() + f",\n  .LEVEL({lv})\n"
        done.append(f"{name} (LEVEL {lv})")
        return f"relay_station\n#({params})\n{name}\n("

    out = re.sub(r"^(fifo|relay_station)\n#\(((?:.*\n)*?)\)\n(\w+)\n\(", one, text, flags=re.M)
    return out, done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("--top", default="dk_top")
    a = ap.parse_args(argv)
    import gen_dk_top
    f = a.work / "hdl" / f"{a.top}.v"
    text = f.read_text()
    out, done = patch(text, gen_dk_top.RELAY)
    want = set(gen_dk_top.RELAY)
    seen = {re.sub(r"_\d+$", "", d.split()[0]) if d.split()[0] not in want else d.split()[0]
            for d in done}
    if not done:
        raise SystemExit(f"relay_params: none of {sorted(want)} in {f}")
    if not (a.work / "hdl" / "relay_station.v").is_file():
        raise SystemExit(f"relay_params: no relay_station.v beside {f}")
    f.write_text(out)
    print(f"relay_params: {len(done)} channel(s) in {f}: {', '.join(done)}"
          + (f"; not in this top: {', '.join(sorted(want - seen))}" if want - seen else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
