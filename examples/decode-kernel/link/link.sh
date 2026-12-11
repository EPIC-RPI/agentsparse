#!/usr/bin/env bash
# The one v++ link of a floorplanned kernel .xo: 300 MHz target (v++ scales the kernel clock
# when it misses; no DDR master, so no unscalable clock of ours), HBM-only connectivity
# from the kernel's map (link/link_ini.py), the floorplan's pre-place Tcl, under a link
# slot of the host, the routed checkpoint and reports kept.
#
#   link/link.sh CONFIG XO WORK_FP OUT      (CONFIG: toy-D | l1b; WORK_FP: asp floorplan
#                                               apply's directory, checked against XO first)
# OUT gets link.ini, link.log, link_started.txt, link_finished.txt, link_exit.txt,
# dk_top.xclbin. A card build: it needs the project lead's go-ahead (AGENTS.md, phase 7).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C=$1; XO=$2; FPW=$3; D=$4
source "$HERE/paths.sh"
export ASP_SLOT_POLICY=${ASP_SLOT_POLICY:-wait}
mkdir -p "$D"; cd "$D" || exit 1
asp floorplan check "$FPW" "$XO" || { echo "the .xo is not the floorplanned kernel: no link"; exit 2; }
python "$HERE/link_ini.py" "$C" > link.ini || exit 2
grep -q "DDR" link.ini && { echo "a DDR binding in link.ini: no link"; exit 2; }
source "$XILINX_ROOT/Vitis/2023.2/settings64.sh" > /dev/null 2>&1
date -Is > link_started.txt
asp slots run --kind link --name "dk-top-link-$C" --keep-link "$D" -- v++ --link --target hw \
  --platform xilinx_u280_gen3x16_xdma_1_202211_1 --kernel_frequency 300 \
  --config "$D/link.ini" --save-temps --temp_dir _x --log_dir link_logs --report_dir reports \
  --vivado.prop "run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$FPW/asp_floorplan/preplace.tcl" \
  -o "$D/dk_top.xclbin" "$XO" > link.log 2>&1
rc=$?; date -Is > link_finished.txt; echo $rc > link_exit.txt; echo "link $C exit=$rc"
exit $rc
