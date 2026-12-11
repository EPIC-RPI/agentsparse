"""--areas for asp floorplan solve from the out-of-context syntheses (ooc_tasks.tcl,
ooc_rtl.tcl): every instance <module>_<i> of the graph (work/graph.json) whose module was
synthesized gets that module's LUT, FF, BRAM (18K), URAM and DSP. After dk-skel2's
scripts/areas_json.py.
    python areas_json.py WORK OOC_DIR OUT.json [MORE_OOC_DIR ...] [--table]
A module found in several OOC directories takes the last one's; --table gives the RTL units
(attn_task, lin4_*: synthesized in their own studies) link/areas_l1b.py's table rows; an
HLS task without a synthesis stays missing (never a table row: those are older builds')."""
import json
import re
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "--table"]
TABLE = "--table" in sys.argv[1:]
work, ooc, out = Path(args[0]), Path(args[1]), Path(args[2])
oocs = [ooc] + [Path(a) for a in args[3:]]
g = json.loads((work / "graph.json").read_text())
tasks = g["tasks"][g["top"]]["tasks"]


def util(rpt):
    t = rpt.read_text()

    def num(label):
        m = re.search(r"^\|\s*" + re.escape(label) + r"\*?\s*\|\s*([\d.]+)", t, re.M)
        return float(m.group(1)) if m else 0.0
    return {"LUT": int(num("CLB LUTs")), "FF": int(num("CLB Registers")),
            "BRAM": int(2 * num("Block RAM Tile")), "URAM": int(num("URAM")), "DSP": int(num("DSPs"))}


areas, missing, tot = {}, [], 0
for name, objs in tasks.items():
    rpts = [d / name / "util.rpt" for d in oocs if (d / name / "util.rpt").is_file()]
    rpt = rpts[-1] if rpts else None
    if rpt is None and TABLE and name.startswith(("attn_task", "lin4_")):   # the RTL units only
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import areas_l1b
        row = areas_l1b.table("q").get(name)
        if row and row[0]:
            for i in range(len(objs)):
                areas[f"{name}_{i}"] = {"LUT": row[0], "FF": row[1], "BRAM": int(2 * row[2]),
                                        "URAM": 0, "DSP": row[3]}
                tot += row[0]
            continue
    if rpt is not None:
        a = util(rpt)
        for i in range(len(objs)):
            areas[f"{name}_{i}"] = a
            tot += a["LUT"]
    else:
        missing.append(name)
out.write_text(json.dumps(areas, indent=1))
print(f"{len(areas)} instances, {tot} LUT -> {out}; without a synthesis: {missing}")
