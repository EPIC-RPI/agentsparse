"""Build the two TAPA work directories the real-TAPA functional check simulates
(tests/test_floorplan_tapa.py): ``tapa analyze`` and ``tapa synth`` (Vitis HLS, so a host
slot) of kernel_rtl.cpp and kernel_async.cpp into OUT/rtl and OUT/async. The output carries
the HLS tool's headers and is never committed: build it in scratch and point the test at it
with ASP_FP_TAPA_WORK=OUT::

    python tests/data/floorplan/tapa_real/build.py OUT [--tapa TAPA] [--hls VITIS_HLS]

TAPA comes from the site file (tools.tapa) unless given; Vitis HLS from the site's
tools.vitis_hls (its install directory is XILINX_HLS)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART, PERIOD_NS = "xcu280-fsvh2892-2L-e", "3.33"
DESIGNS = {"rtl": "kernel_rtl.cpp", "async": "kernel_async.cpp"}


def main() -> int:
    from agentsparse.hwtools.site import tool_path

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--tapa", default=tool_path("tapa"))
    ap.add_argument("--hls", default=tool_path("vitis_hls"))
    a = ap.parse_args()
    if not a.tapa or not a.hls:
        sys.exit("needs tapa (site tools.tapa) and vitis_hls (site tools.vitis_hls)")
    hls_dir = Path(a.hls).resolve().parent.parent
    env = {**os.environ, "XILINX_HLS": str(hls_dir),
           "PATH": f"{Path(a.hls).parent}:/usr/bin:/bin"}
    a.out.mkdir(parents=True, exist_ok=True)
    for name, src in DESIGNS.items():
        work = (a.out / name).resolve()
        cmd = [sys.executable, "-m", "agentsparse.cli", "slots", "run", "--kind", "synth",
               "--name", f"fp-tapa-{name}", "--", "nice", "-n", "19", a.tapa, "-w", str(work),
               "analyze", "-f", str(HERE / src), "-t", "FpTop", "synth", "--part-num", PART,
               "--clock-period", PERIOD_NS, "-j", "1"]
        with (a.out / f"{name}.log").open("w") as log:
            r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode or not (work / "hdl").is_dir():
            print(f"{name}: tapa failed ({a.out / f'{name}.log'})")
            return 2
        print(f"{name}: {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
