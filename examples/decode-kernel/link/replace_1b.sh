#!/usr/bin/env bash
# A second placement and route of the 1B link from its post-opt checkpoint, with a chosen lever,
# into a NEW directory (a project note): the first link's implementation run is copied, its own
# run script (which v++ generated to resume at place_design) is re-pointed at the copy and
# given the lever, Vivado runs it (place, phys_opt with the replication hook, route, bitstream),
# and v++ packages the routed checkpoint (--reuse_impl). Costs placement + route + bitstream
# only. Run once (link_1b_r2, 2026-11-29: routed, packaging needed the link/int copy below).
#
#   link/replace_1b.sh NEW PLACE_DIRECTIVE [ROUTE_DIRECTIVE] [EXTRA_PRE_PLACE.tcl] [EXTRA_PRE_PHYS_OPT.tcl]
#     e.g. replace_1b.sh $DK_WORK/link_1b_r2 AltSpreadLogic_high
#          replace_1b.sh $DK_WORK/link_1b_r3 SSI_SpreadLogic_high AggressiveExplore "" \
#                        link/slr_xopt.tcl
# SRC (default $DK_WORK/link_1b): the first link (read only; it must not
# be running). CORES (default 0-23,56-63).
set -uo pipefail
NEW=$1; PD=$2; RD=${3:-Default}; EXTRA=${4:-}; EXTRA_P=${5:-}
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"
SRC=${SRC:-$DK_WORK/link_1b}
CORES=${CORES:-0-23,56-63}
V=_x/link/vivado/vpl
[[ -e $NEW ]] && { echo "$NEW exists: a new directory, please"; exit 2; }
[[ -f $SRC/$V/prj/prj.runs/impl_1/level0_wrapper_opt.dcp ]] || { echo "no post-opt checkpoint in $SRC"; exit 2; }
mkdir -p "$NEW/$V" && cd "$NEW" || exit 2
# the implementation's tree without the first run's later checkpoints
rsync -a --exclude 'prj.runs/impl_1/level0_wrapper_placed.dcp' --exclude 'prj.runs/impl_1/level0_wrapper_physopt.dcp' \
  --exclude 'prj.runs/impl_1/level0_wrapper_routed*.dcp' --exclude '*.bit' "$SRC/$V/" "$NEW/$V/" || exit 3
cp "$SRC"/link.ini "$SRC"/kernel_fp.xo "$NEW/"
R=$NEW/$V/prj/prj.runs/impl_1
# re-point every absolute path of the copied run at the copy (the floorplan's Tcl stays the first link's)
for f in "$R/level0_wrapper.tcl" "$NEW/$V"/scripts/impl_1/*.tcl; do
  sed -i "s#$SRC/_x#$NEW/_x#g" "$f"
done
sed -i "s#^  place_design \$#  place_design -directive $PD#; s#^  route_design \$#  route_design -directive $RD#" "$R/level0_wrapper.tcl"
grep -q "place_design -directive $PD" "$R/level0_wrapper.tcl" || { echo "place_design line not found"; exit 4; }
[[ -n $EXTRA ]] && echo "source $EXTRA" >> "$NEW/$V/scripts/impl_1/_full_place_pre.tcl"
[[ -n $EXTRA_P ]] && echo "source $EXTRA_P" >> "$NEW/$V/scripts/impl_1/_full_phys_opt_pre.tcl"
echo "lever: place $PD, route $RD, pre-place ${EXTRA:-none}, pre-phys_opt ${EXTRA_P:-none}" | tee stages.log
source "$XILINX_ROOT/Vivado/2023.2/settings64.sh" > /dev/null 2>&1
date -Is > impl_started.txt
( cd "$R" && nice -n 19 taskset -c "$CORES" vivado -mode batch -nojournal -log runme_r.log -source level0_wrapper.tcl ) > impl.out 2>&1
echo "implementation exit $? ($R/runme_r.log)" | tee -a stages.log
[[ -f $R/level0_wrapper_routed.dcp ]] || exit 5
source "$XILINX_ROOT/Vitis/2023.2/settings64.sh" > /dev/null 2>&1
# --reuse_impl does not remake the system link's files: its cf2sw step needs the first link's
# link/int (address_map.xml and the rest), so they are copied into the fresh temp dir first.
# KEEP the first link's _x/link/int: without it no second route can be packaged.
[[ -f $SRC/_x/link/int/address_map.xml ]] || { echo "no $SRC/_x/link/int/address_map.xml: cannot package" | tee -a stages.log; exit 6; }
mkdir -p "$NEW/_xr/link/int" && cp -a "$SRC"/_x/link/int/. "$NEW/_xr/link/int/" || exit 6
nice -n 19 taskset -c "$CORES" v++ --link --target hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 \
  --config "$NEW/link.ini" --temp_dir "$NEW/_xr" --log_dir link_logs --report_dir reports \
  --reuse_impl "$R/level0_wrapper_routed.dcp" -o "$NEW/dk_top.xclbin" "$NEW/kernel_fp.xo" > package.log 2>&1
echo "package exit $?" | tee -a stages.log
