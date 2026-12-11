"""What `tapa compile` reported for the kernel program: per task its instance count, Vitis
HLS's area estimate and estimated clock, and every pipelined loop whose interval is not 1.
Estimates of csynth, not of Vivado (they have been pessimistic by large factors on these
tasks: the study's design log); scratch output, not records.

    python link/report.py WORK
"""

from __future__ import annotations

import glob
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main(argv=None) -> int:
    work = Path((argv or sys.argv[1:])[0])
    rep = json.loads((work / "report.json").read_text())
    est, loops = {}, []
    for f in sorted(glob.glob(str(work / "report" / "*_csynth.xml"))):
        root = ET.parse(f).getroot()
        name = Path(f).name[:-len("_csynth.xml")]
        e = root.find(".//EstimatedClockPeriod")
        if e is not None:
            est[name] = float(e.text)
        table = root.find(".//SummaryOfLoopLatency")
        for lp in (table if table is not None else []):
            ii = lp.find("PipelineII")
            if ii is not None and ii.text != "1":
                loops.append((name, lp.tag, ii.text))
    tot = rep["area"]["total"]
    print(f"total (HLS estimate): LUT {tot['LUT']}, FF {tot['FF']}, BRAM18 {tot['BRAM_18K']}, "
          f"DSP {tot['DSP']}")
    print("| Task | n | LUT | FF | BRAM18 | DSP | est. clock ns |")
    print("|---|---|---|---|---|---|---|")
    rows = rep["area"]["breakdown"].items()
    for k, v in sorted(rows, key=lambda x: -x[1]["area"]["total"]["LUT"] * x[1]["count"]):
        a = v["area"]["total"]
        print(f"| `{k}` | {v['count']} | {a['LUT']} | {a['FF']} | {a['BRAM_18K']} | {a['DSP']} | "
              f"{est.get(k, '?')} |")
    print("pipelined loops with an interval other than 1:")
    for name, loop, ii in loops:
        print(f"  {loop}: II {ii} ({name[:70]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
