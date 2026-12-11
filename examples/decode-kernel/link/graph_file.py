#!/usr/bin/env python3
"""The kernel's task graph as a file for `asp floorplan solve --graph` (framework
docs/floorplan.md, "agentsparse-taskgraph/1"), from `tapa analyze`'s work/graph.json and the
generated top: a floorplan ESTIMATE before any `tapa compile` (analyze takes seconds and no
HLS; solve --tapa needs the compiled work directory). Tasks and FIFOs are TAPA's; a FIFO's
width is its element type's in the generated dk_top.h plus TAPA's end-of-transaction bit;
areas from link/areas_l1b.py's table.

    python link/graph_file.py WORK DK_TOP_H OUT.json [--had 2|4] [--p N]

--p N: an alternative with N weight lanes, made by dropping the lane groups and weight
readers N and above with their FIFOs from the graph (the collector and the fork keep their
areas: a what-if for the area table, not a graph any compile produced).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import areas_l1b  # noqa: E402

# element widths of the top's stream types (kernel contract 3.2; the units' headers)
WIDTH = {"bus_t": 136, "stat_t": 128, "cmd_t": 128, "done_t": 128, "erow_t": 257, "vec_t": 513,
         "xq_t": 257, "xs_t": 128, "acc_t": 129, "kw_t": 257, "w32_t": 32, "tok_t": 256,
         "dkm::sbw_t": 257, "dkm::kvaw_t": 64, "dkm::kvw_t": 289, "dkm::kvb_t": 8,
         "dkm::mreq_t": 72, "dkm::mrsp_t": 259}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("top_h", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--had", type=int, default=2)
    ap.add_argument("--p", type=int)
    a = ap.parse_args()
    g = json.loads((a.work / "graph.json").read_text())
    top = g["tasks"][g["top"]]
    types = {}
    for m in re.finditer(r"tapa::streams?<([^>]*(?:<\d+>)?[^>]*)>\s+(\w+)\(", a.top_h.read_text()):
        types[m.group(2)] = m.group(1).split(",")[0].strip()

    def width(fifo: str) -> int:
        t = types[fifo.split("[")[0]]
        m = re.fullmatch(r"ap_uint<(\d+)>", t)
        return (int(m.group(1)) if m else WIDTH[t]) + 1

    area = areas_l1b.table(a.had)
    tasks = {}
    for mod, objs in top["tasks"].items():
        lut, ff, bram, dsp, _ = area[mod]
        for i, o in enumerate(objs):
            ports = [{"name": re.sub(r"\[(\d+)\]", r"_\1", v["arg"]), "width": 256}
                     for v in o["args"].values() if "mmap" in v["cat"]]
            tasks[f"{mod}_{i}"] = {"module": mod, "area": {"LUT": lut, "FF": ff,
                                                           "BRAM": int(2 * bram), "URAM": 0,
                                                           "DSP": dsp}, "ports": ports}
    fifos = {}
    for name, f in top["fifos"].items():
        fifos[re.sub(r"\[(\d+)\]", r"_\1", name)] = {
            "from": "{}_{}".format(*f["produced_by"]), "to": "{}_{}".format(*f["consumed_by"]),
            "width": width(name), "depth": f["depth"]}
    if a.p is not None:
        drop = {t for t, v in tasks.items() if v["module"] in ("lin4_lane", "w_rd")
                and int(t.rsplit("_", 1)[1]) >= a.p}
        tasks = {t: v for t, v in tasks.items() if t not in drop}
        fifos = {f: v for f, v in fifos.items() if v["from"] not in drop and v["to"] not in drop}
    a.out.write_text(json.dumps({"format": "agentsparse-taskgraph/1", "top": g["top"],
                                 "tasks": tasks, "fifos": fifos}, indent=1))
    print(f"{len(tasks)} tasks, {sum(t['area']['LUT'] for t in tasks.values()):,} LUT, "
          f"{len(fifos)} FIFOs -> {a.out}")


if __name__ == "__main__":
    main()
