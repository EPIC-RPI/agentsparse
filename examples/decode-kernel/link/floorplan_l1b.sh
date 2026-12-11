#!/usr/bin/env bash
# The l1b kernel's floorplan for a link, from a compiled work directory (link/compile.sh
# l1b | l1bh4): solve with the per-task areas and a routed link's occupancy calibration,
# apply, pack with the RTL units, check. The framework's recipe (slr-floorplan skill;
# docs/floorplan.md), with this kernel's choices written down once:
#
#   link/floorplan_l1b.sh HW UNITS OUT [HAD]      HW: compile.sh's OUT (HW/work);
#       UNITS: the RTL exports at NP = P (compile.sh's third argument); HAD: 2 or 4 (the
#       areas' d_had row; default 4)
#   OUT/areas.json, link.ini, fp/ (solve), work_fp/ (apply), kernel_fp.xo
#
# Choices (the project's, 2026-11-28, with the reasons of the study's design log):
# - calibration: the skeleton's link 4 (32 HBM masters, routed, met 300 MHz) and the
#   floorplan it was built from; SLR0 capped (--max-occupancy 0=CAP0, default 0.85 in the
#   solver's units, which lands its task load at about 60k LUT: link 4 met timing at 58k
#   with no margin, link 1 failed at 111k);
# - SLR0 holds what has a memory port or serves one, and d_qkv beside the appenders:
#   groups keep each small-buffer master with its clients, each kv_app with its kv_mem,
#   d_qkv with the appenders; the lanes go where the solver puts them (SLR1), their weight
#   streams crossing;
# - the element chain split by two groups, because the solver left to itself puts either
#   200k LUT of tasks in SLR1 or 235k in SLR2 (SLR1 carries about 70k LUT of platform and
#   crossing logic that SLR2 does not, so about 177k / 211k is the even split): the engines
#   with d_anorm, d_had, d_swiglu, d_norm, d_quant (SLR2 by the solver's choice); lin4's
#   decoder and collector with d_rope, d_rscale, d_state, d_embed, d_argmax and the
#   sequencer (SLR1, with the lanes);
# - apply: a reset register per task (--reset-tree task: link 4), the custom-RTL tasks'
#   handshake declared (--ctrl-hs attn_task and lin4's four).
# No vendor tool but the pack's (asp export pack takes a slot itself). Nothing is linked.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HW=$1; U=$2; OUT=$3; HAD=${4:-4}
source "$HERE/paths.sh"
export ASP_SLOT_POLICY=${ASP_SLOT_POLICY:-wait}
PLAT="$(python -c 'import agentsparse, pathlib; print(pathlib.Path(agentsparse.__file__).parent / "flow/data/fit_u280_region.json")')"
CAL_LINK=${CAL_LINK:-$HERE/link_1b_n2/cal}                 # link 4's phys_regions.tsv (committed)
CAL_FP=${CAL_FP:-$HERE/link_1b_n2/cal/floorplan.json}      # the floorplan link 4 was built from
mkdir -p "$OUT"; cd "$OUT"
python "$HERE/areas_l1b.py" "$HW/work" areas.json --had "$HAD"
python "$HERE/link_ini.py" l1b > link.ini
G=(--group sb_rd_0,e_rd_sb_0,g_rd_sb_0,t_rd_sb_0 --group sb_rw_0,r_rd_sb_0,p_wr_sb_0,K_stat_sb_0
   --group d_qkv_0,kv_app_0
   --group d_had_0,d_swiglu_0,d_anorm_0,d_norm_0,d_quant_0,attn_task_0,attn_task_1
   --group lin4_dec_0,lin4_coll_0,d_rope_0,d_rscale_0,d_state_0,d_embed_0,d_argmax_0,K_seq_0,K_seq_clk_0)
for j in 0 1 2 3 4 5 6 7; do G+=(--group "kv_app_$j,kv_mem_$j"); done
rm -rf fp work_fp
asp floorplan solve --platform "$PLAT" --tapa "$HW/work" --areas areas.json \
  --connectivity link.ini --out fp --occupancy-from "$CAL_LINK" \
  --calibration-floorplan "$CAL_FP" --max-occupancy "0=${CAP0:-0.85}" "${G[@]}" | tee solve.log
[[ -n ${SOLVE_ONLY:-} ]] && exit 0
asp floorplan apply "$HW/work" --floorplan fp/floorplan.json --out work_fp --platform "$PLAT" \
  --connectivity link.ini --reset-tree task --ctrl-hs attn_task --ctrl-hs lin4_dec \
  --ctrl-hs lin4_fork --ctrl-hs lin4_lane --ctrl-hs lin4_coll | tee apply.log
# the adapters' parameters again: apply writes a fresh top (compile.sh, MMAP_BUF / MMAP_AW)
MMAP_BUF=${MMAP_BUF-26}; MMAP_AW=${MMAP_AW-34}   # adopted 2026-11-28 (the study's design log); set empty for TAPA's
if [[ -n ${MMAP_BUF:-}${MMAP_AW:-} ]]; then
  python "$HERE/mmap_params.py" work_fp ${MMAP_BUF:+--buffer $MMAP_BUF} ${MMAP_AW:+--addr $MMAP_AW} || exit 1
fi
E=(--export "$U/attn_rtl" --export "$U/l4dec_rtl" --export "$U/l4fork_rtl" --export "$U/l4lane_rtl"
   --export "$U/l4coll_rtl")
asp export pack work_fp "${E[@]}" --out "$OUT/kernel_fp.xo" > pack.log 2>&1 || { tail -5 pack.log; exit 1; }
tail -1 pack.log
asp floorplan check work_fp "$OUT/kernel_fp.xo" | tee check.log
