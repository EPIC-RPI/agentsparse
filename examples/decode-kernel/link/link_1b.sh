#!/usr/bin/env bash
# The first 1B link, start to end, in the order of the pre-link procedure (log 2026-11-28 13:22):
# floorplan (the framework's fp_1b.py: solve in link 4's shape, then apply), the adapters'
# parameters on the applied top, pack, asp floorplan check, the floorplanned .xo co-simulated
# (the l1b refused call on the diagnostic bench), v++ to vpl.impl.opt_design, a dry run of the
# pre-place Tcl on the post-opt checkpoint, then v++ resumed from vpl.impl.place_design. Every
# stage stops the script on failure. A card build: run ONLY on a go-ahead for bitstream builds.
#
#   link/link_1b.sh OUT [STAGE]
#     OUT    a new directory (link.ini, areas.json, fp/, kernel_fp.xo, cosim/, link/)
#     STAGE  all (default) | pre (up to the co-simulation) | opt (v++ to opt_design and the
#            dry run) | place (v++ from place_design)
# Inputs (paths: link/paths.sh, DK_WORK; the bitstream on the card: link/RELINK.md and
# link/link_1b_n2/settings.env): L1B_WORK (the TAPA work directory of the l1b compile, or a
# file holding its path; default $DK_WORK/hw_l1b/work), OOC1 / OOC2 (the out-of-context
# directories, the newer second; default OOC1 the committed area rows of the N2 link,
# link/link_1b_n2/areas, and no OOC2), OOCX (more, space-separated, newest last), UNITS (the
# RTL exports; default $DK_WORK/units_np22), HOSTBIN (the l1b host for the floorplanned refused
# call; its top's arguments must be the .xo's; default $DK_WORK/tapa_l1b/tapa_sim_l1b),
# REFUSED_CALL (that call's call.txt, link/refused_call.py; default $DK_WORK/refused/call.txt).
# FLOORPLAN (a solved floorplan.json: applied as it is, no solve; link/link_1b_n2/floorplan.json
# is the bitstream on the card's: the solver's optimum is not unique, RELINK.md).
# CORES (default 0-23,56-63) for every tool; one link slot (asp slots run --kind link).
# Levers (a project note): BUFFER (default 26) the adapters' BufferSize (128: lever 4, the 32 adapters'
# address and data buffers in BRAM: TAPA's templates switch at a real depth of 128 or more);
# PLACE_DIR / ROUTE_DIR (default: v++'s) place_design and route_design directives; SLR_XOPT=1
# runs link/slr_xopt.tcl (phys_opt_design -slr_crossing_opt) after the replication hook in
# the pre-phys_opt Tcl (the order of link_1b_r2: lever 2); POST_PPO (default empty) a post-route
# phys_opt_design directive (AggressiveExplore: link_1b_r2's routed checkpoint, -0.320 -> -0.290).
#
# Watch list (opt and place were started by hand; OUT/RUNME.txt has the commands):
#   - dry run: DRYRUN_OK and "ASP_FLOORPLAN_DONE N of N patterns" in OUT/dryrun.log;
#   - the placer's own pre-place Tcl: ASP_FLOORPLAN_DONE N of N in the impl_1 runme.log;
#   - after placement: the post-place WNS (impl_1 runme.log, "Post Placement Timing Summary");
#   - the router's first global iteration (a project note's stop rule): stop on "Route 35-447", or on
#     WNS < -1.0 ns or TNS < -1,000 ns after global iteration 0;
#   - phys_opt: the hook's "ASP_CE_REPL_DONE <n> nets" line (a project note).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; STUDY="$(dirname "$HERE")"
D=$1; STAGE=${2:-all}
source "$HERE/paths.sh"
W=${L1B_WORK:-$DK_WORK/hw_l1b/work}; [[ -f $W ]] && W=$(cat "$W")   # a directory, or a file naming it
OOC1="${OOC1:-$HERE/link_1b_n2/areas}"; OOC2="${OOC2:-}"   # areas_json.py: WORK OOC OUT [MORE_OOC ...]
U="${UNITS:-$DK_WORK/units_np22}"
FP1B=$HERE/fp_1b.py
CORES=${CORES:-0-23,56-63}
PY=$DK_PY
export ASP_SLOT_POLICY=${ASP_SLOT_POLICY:-wait}
T="nice -n 19 taskset -c $CORES"
mkdir -p "$D"; cd "$D" || exit 1
say() { echo "== $1: $(date +%T)" | tee -a stages.log; }
E=(--export "$U/attn_rtl" --export "$U/l4dec_rtl" --export "$U/l4fork_rtl" --export "$U/l4lane_rtl"
   --export "$U/l4coll_rtl")
if [[ $STAGE == all || $STAGE == pre ]]; then
  say "connectivity (kernel dk_pack.link_lines at the pin: map m2) and areas"
  $PY "$HERE/link_ini.py" l1b > link.ini || exit 2
  grep -q DDR link.ini && { echo "a DDR binding: no link"; exit 2; }
  $PY "$HERE/areas_json.py" "$W" $OOC1 areas.json $OOC2 ${OOCX:-} --table | tee -a stages.log || exit 2
  say "floorplan: fp_1b.py (${FLOORPLAN:+apply $FLOORPLAN, no }solve, apply)"
  $T $PY "$FP1B" "$W" areas.json --connectivity link.ini --out fp --cap "${CAPS:-0.80,0.85}" \
    ${FLOORPLAN:+--floorplan "$FLOORPLAN"} > fp.out 2>&1 || { tail -5 fp.out; exit 3; }
  grep "solve at upper-half cap" fp.out | tee -a stages.log
  [[ -f fp/solve.cap0.85.log ]] && echo "NOTE: the 0.80 cap did not fit; the floorplan is the 0.85 fallback" | tee -a stages.log
  cat fp/summary.md >> stages.log
  say "the adapters' parameters on the applied top, pack, check"
  $PY "$HERE/mmap_params.py" fp/apply --buffer "${BUFFER:-26}" --addr 34 | tee -a stages.log || exit 3
  $PY "$HERE/relay_params.py" fp/apply | tee -a stages.log || exit 3   # the graph's register slices
  # asp export pack accepts the applied top only with the digest apply recorded for it. The relays are a
  # deliberate edit of that top after apply (apply needs every channel a fifo), so record the new digest;
  # asp floorplan check below still compares the packed top against this directory.
  $PY - fp/apply <<'PYEOF' | tee -a stages.log || exit 3
import hashlib, json, pathlib, sys
w = pathlib.Path(sys.argv[1]); r = w / "asp_floorplan" / "report.json"; j = json.loads(r.read_text())
j["written"]["hdl/dk_top.v"] = hashlib.sha256((w / "hdl" / "dk_top.v").read_bytes()).hexdigest()
j["edited_after_apply"] = ["link/mmap_params.py", "link/relay_params.py"]
r.write_text(json.dumps(j, indent=1)); print("apply report: digest of hdl/dk_top.v recorded after the relay edit")
PYEOF
  grep -c "BufferSize(${BUFFER:-26})" fp/apply/hdl/dk_top.v | sed 's/^/async_mmap instances with BufferSize '"${BUFFER:-26}"' in fp\/apply: /' | tee -a stages.log
  $T asp export pack fp/apply "${E[@]}" --out "$D/kernel_fp.xo" > pack.log 2>&1 || { tail -5 pack.log; exit 3; }
  asp floorplan check fp/apply "$D/kernel_fp.xo" | tee -a stages.log || exit 3
  say "the floorplanned .xo in RTL: the l1b refused call (diagnostic bench; 20 commands)"
  HOSTBIN=${HOSTBIN:-$DK_WORK/tapa_l1b/tapa_sim_l1b}
  RC_TXT=${REFUSED_CALL:-$DK_WORK/refused/call.txt}
  DIAG_ONLY=1 DIAG_ARGS="--quiet 100000" $T asp slots run --kind synth --name dk-fpcosim -- \
    "$STUDY/sim/tapa/cosim.sh" "$D/kernel_fp.xo" "$HOSTBIN" "$(dirname "$RC_TXT")" "$D/cosim" \
    "$RC_TXT" > cosim.log 2>&1
  grep "diagnostic bench" cosim.log | tee -a stages.log
  grep -q "diagnostic bench exit 0: 20 commands" cosim.log || exit 4
fi
PHYS_PRE=$HERE/ce_replicate.tcl
if [[ ${SLR_XOPT:-0} == 1 ]]; then   # the replication hook, then the crossing pass (link_1b_r2's order)
  PHYS_PRE=$D/physopt_pre.tcl
  printf 'source %s\nsource %s\n' "$HERE/ce_replicate.tcl" "$HERE/slr_xopt.tcl" > "$PHYS_PRE"
fi
VPP=(v++ --link --target hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 --kernel_frequency 300
     --config "$D/link.ini" --save-temps --temp_dir "$D/_x" --log_dir link_logs --report_dir reports
     --vivado.prop "run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$D/fp/apply/asp_floorplan/preplace.tcl"
     --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true
     --vivado.prop "run.impl_1.STEPS.PHYS_OPT_DESIGN.TCL.PRE=$PHYS_PRE")
[[ -n ${PLACE_DIR:-} ]] && VPP+=(--vivado.prop "run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=$PLACE_DIR")
[[ -n ${ROUTE_DIR:-} ]] && VPP+=(--vivado.prop "run.impl_1.STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE=$ROUTE_DIR")
[[ -n ${POST_PPO:-} ]] && VPP+=(--vivado.prop run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED=true
                              --vivado.prop "run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE=$POST_PPO")
VPP+=(-o "$D/dk_top.xclbin" "$D/kernel_fp.xo")
# the phys_opt hook assumes the kernel cell level0_i/ulp/dk_top_1/inst: link.ini's nk=dk_top:1:dk_top_1
source "$XILINX_ROOT/Vitis/2023.2/settings64.sh" > /dev/null 2>&1
if [[ $STAGE == all || $STAGE == opt ]]; then
  say "v++ to vpl.impl.opt_design"
  date -Is > link_started.txt
  $T asp slots run --kind link --name dk-top-link-1b --keep-link "$D" -- "${VPP[@]}" \
    --to_step vpl.impl.opt_design > link_opt.log 2>&1 || { tail -5 link_opt.log; exit 5; }
  say "dry run of the pre-place Tcl on the post-opt checkpoint"
  DCP="$D/_x/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_opt.dcp"
  [[ -f $DCP ]] || { echo "no $DCP"; exit 6; }
  source "$XILINX_ROOT/Vivado/2023.2/settings64.sh" > /dev/null 2>&1
  $T asp slots run --kind link --name dk-top-dryrun-1b -- vivado -mode batch -nojournal -log "$D/dryrun.log" \
    -source "$HERE/dryrun_preplace.tcl" \
    -tclargs "$DCP" "$D/fp/apply/asp_floorplan/preplace.tcl" "$D/dryrun" > dryrun.out 2>&1
  grep "ASP_FLOORPLAN_DONE\|ASP_FLOORPLAN_SLOT\|DRYRUN_" dryrun.log | tee -a stages.log
  grep -q "^DRYRUN_OK" dryrun.log || exit 6
  grep -Eq "ASP_FLOORPLAN_DONE ([0-9]+) of \1 patterns" dryrun.log || { echo "not every pattern placed"; exit 6; }
fi
if [[ $STAGE == all || $STAGE == place ]]; then
  say "v++ from vpl.impl.place_design"
  $T asp slots run --kind link --name dk-top-link-1b --keep-link "$D" -- "${VPP[@]}" \
    --from_step vpl.impl.place_design > link.log 2>&1
  rc=$?; date -Is > link_finished.txt; echo $rc > link_exit.txt; say "link exit $rc"
  exit $rc
fi
