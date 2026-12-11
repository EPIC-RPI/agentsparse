#!/usr/bin/env bash
# cosim_mon.sh COSIM_DIR PORT...: re-run a kept TAPA fast co-simulation (--xosim_work_dir)
# with tapa/axi_mon.sv.in bound on each PORT (a top-level mmap name); prints the AXIMON
# lines. Run under `asp slots run --kind synth` (Vivado's xsim).
set -euo pipefail
D=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
rm -f "$D"/output/axi_mon_*.sv
for P in "$@"; do sed "s/@P@/$P/g" "$HERE/axi_mon.sv.in" > "$D/output/axi_mon_$P.sv"; done
cd "$D/output"
vivado -mode batch -source run/run_cosim.tcl -nojournal -log mon.log > mon.out 2>&1 || true
grep -h AXIMON mon.out | sort -u
