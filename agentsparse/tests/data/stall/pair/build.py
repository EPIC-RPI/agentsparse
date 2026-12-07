"""Build the two variants of the stall harness's regression task (pair.cpp: FA_DEPTH 2,
which deadlocks in RTL, and FA_DEPTH 8, its fix) with Vitis HLS: C simulation (tb.cpp,
which writes the stream files) and C synthesis, in one host slot of kind hls per variant.
The output carries the HLS tool's generated RTL and is never committed: build it in
scratch and point the test at it with ASP_STALL_HLS_WORK=OUT::

    python tests/data/stall/pair/build.py OUT [--hls VITIS_HLS] [--cosim]

OUT/<variant>/ then holds rtl/ (syn/verilog), streams/ (a.hex, b.hex, out.hex from C
simulation), csim.json ({"ok": ..., "line": the bench's verdict line}) and vitis_hls.log.
``--cosim`` also runs Vitis HLS's C/RTL co-simulation (its own deadlock detection; xsim,
minutes) and records its verdict line in cosim.json. Vitis HLS comes from the site's
tools.vitis_hls unless given."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART, PERIOD_NS = "xcu280-fsvh2892-2L-e", "3.33"
VARIANTS = {"shallow": 2, "deep": 8}

TCL = """\
open_project -reset proj
set_top pair_top
add_files {src} -cflags "-DFA_DEPTH={depth}"
add_files -tb {tb} -cflags "-DFA_DEPTH={depth}"
open_solution -reset sol -flow_target vivado
set_part {part}
create_clock -period {period}
csim_design -argv "{streams}"
csynth_design
{cosim}
exit
"""


def main() -> int:
    from agentsparse.hwtools.site import tool_path

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--hls", default=tool_path("vitis_hls"))
    ap.add_argument("--cosim", action="store_true")
    a = ap.parse_args()
    if not a.hls:
        sys.exit("needs vitis_hls (site tools.vitis_hls)")
    for name, depth in VARIANTS.items():
        work = (a.out / name).resolve()
        if work.exists():
            shutil.rmtree(work)
        streams = work / "streams"
        streams.mkdir(parents=True)
        cosim = "catch {cosim_design -trace_level none} err\nputs \"COSIM_RESULT $err\""
        (work / "run.tcl").write_text(TCL.format(
            src=HERE / "pair.cpp", tb=HERE / "tb.cpp", depth=depth, part=PART,
            period=PERIOD_NS, streams=streams, cosim=cosim if a.cosim else ""))
        cmd = [sys.executable, "-m", "agentsparse.cli", "slots", "run", "--kind", "hls",
               "--name", f"stall-pair-{name}", "--", "nice", "-n", "19", a.hls, "-f",
               str(work / "run.tcl")]
        log_path = work / "vitis_hls.log"
        with log_path.open("w") as log:
            r = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT)
        log = log_path.read_text(errors="replace")
        line = next((ln for ln in log.splitlines() if ln.startswith("TB ")), None)
        (work / "csim.json").write_text(json.dumps({"ok": line == "TB PASS", "line": line}))
        if a.cosim:
            hits = [ln for ln in log.splitlines()
                    if re.search(r"DEADLOCK|COSIM_RESULT|\*\*\* C/RTL co-simulation", ln)]
            (work / "cosim.json").write_text(json.dumps({"lines": hits[:40]}, indent=1))
        verilog = work / "proj" / "sol" / "syn" / "verilog"
        if r.returncode or not verilog.is_dir():
            print(f"{name}: vitis_hls failed ({log_path})")
            return 2
        shutil.copytree(verilog, work / "rtl")
        print(f"{name}: {work} (C simulation: {line})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
