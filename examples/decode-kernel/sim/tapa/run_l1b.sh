#!/usr/bin/env bash
# The l1b kernel program (hw/tapa/dk_kernel.cpp at gen/kernel_l1b: P = 22, the 32-master
# map, the split linear engine) in TAPA's software simulation on a call of the packed 1B
# card images, compared with the reference run of that call. The HLS tasks run as C++, the
# RTL units (attn_k, lin4's four tasks at NP = 22) as their Verilated exports: nothing is
# replaced by a model of another kind.
#
#   sim/tapa/run_l1b.sh OUT [CALL] [STEPS]     (CALL default dense16, STEPS default 1)
#   IMAGES (default $DK_WORK/card_l1b_hadq_m2/images: dk-export's model/card_l1b.py output),
#   RUNS (its runs/),
#   EXP (default OUT/../units_cm_np22); NO_BUILD=1: the binary of an earlier run
# A script run, not a record.
set -euo pipefail
# PFX: a prefix of every simulation run (a TAPA software simulation spins a thread a task:
# on a shared host e.g. PFX="nice -n 19 taskset -c 8-15")
PFX="${PFX:-nice -n 19}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(dirname "$HERE")"
STUDY="$(dirname "$SIM")"
OUT="$1"; CALL="${2:-dense16}"; STEPS="${3:-1}"
source "$STUDY/link/paths.sh"
IMAGES="${IMAGES:-$DK_WORK/card_l1b_hadq_m2/images}"
RUNS="${RUNS:-$(dirname "$IMAGES")/runs}"
PY=$DK_PY
TAPA=$(command -v tapa)
mkdir -p "$OUT"
EXP="${EXP:-$OUT/../units_cm_np22}"
NP=$(PYTHONPATH="$STUDY/model" $PY -c "import dk_config; print(dk_config.get('l1b').P)")
if [[ -z ${NO_BUILD:-} ]]; then
  SPLIT=1 SPLIT_CM=1 "$SIM/export_units.sh" "$EXP" "$NP" > "$OUT/export_units.log" 2>&1 || { tail -3 "$OUT/export_units.log"; exit 1; }
  SOBJ=(); SLIB=()
  for X in "$EXP/attn_cm" "$EXP/l4dec_cm" "$EXP/l4fork_cm" "$EXP/l4lane_cm" "$EXP/l4coll_cm"; do
    read -r -a A <<< "$($PY -c "from agentsparse.export.tapapack import sim_args; print(' '.join(sim_args('$X')))")"
    n=$(basename "$X")
    $TAPA g++ -- -c "${A[0]}" -std=c++17 -O2 -w $(printf '%s\n' "${A[@]}" | grep '^-I' | tr '\n' ' ') \
        -o "$OUT/$n.o" > "$OUT/build_$n.log" 2>&1
    SOBJ+=("$OUT/$n.o")
    SLIB+=($(printf '%s\n' "${A[@]:1}" | grep -v '^-I' | tr '\n' ' '))
  done
  SLIB=($(printf '%s\n' "${SLIB[@]}" | awk '{n=$0; sub(/.*\//,"",n); if (n ~ /^verilated.*\.o$/) { if (seen[n]++) next } print}'))
  K="${KCFG_NAME:-l1b}"   # l1bh4: the HAD_SHARE 4 kernel
  $PY "$STUDY/hw/tapa/gen_dk_top.py" kernel "$K" > /dev/null
  G="$STUDY/hw/tapa/gen/kernel_$K"
  $TAPA g++ -- -c "$STUDY/hw/tapa/dk_kernel.cpp" -std=c++17 -O2 -w \
      -I"$G" -I"$STUDY/hw/mem/hls" -I"$STUDY/hw/mem/tapa" \
      -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/qkv/hls" -I"$STUDY/hw/qkv/hls/gen" -I"$STUDY/hw/seq" \
      -I"$STUDY/hw/seq/gen" -I"$STUDY/hw/glue" -I"$EXP/attn_cm/tapa" -I"$EXP/l4dec_cm/tapa" \
      -I"$EXP/l4fork_cm/tapa" -I"$EXP/l4lane_cm/tapa" -I"$EXP/l4coll_cm/tapa" \
      -o "$OUT/kernel_l1b.o" > "$OUT/build_kernel_l1b.log" 2>&1 || { grep -m5 "error" "$OUT/build_kernel_l1b.log"; exit 1; }
  $TAPA g++ -- -c "$HERE/host_l1b.cpp" -std=c++17 -O2 -w -I"$G" -I"$STUDY/hw/seq" \
      -I"$STUDY/hw/seq/gen" -o "$OUT/host_l1b.o" > "$OUT/build_host_l1b.log" 2>&1 || { grep -m5 "error" "$OUT/build_host_l1b.log"; exit 1; }
  $TAPA g++ -- "$OUT/host_l1b.o" "$OUT/kernel_l1b.o" "${SOBJ[@]}" "${SLIB[@]}" \
      -o "$OUT/tapa_sim_l1b" > "$OUT/build_l1b.log" 2>&1 || { tail -5 "$OUT/build_l1b.log"; exit 1; }
fi
[[ -n ${BUILD_ONLY:-} ]] && exit 0
C="$OUT/call_${CALL}_$STEPS"
$PY "$STUDY/card/l1b_call.py" "$IMAGES" "$CALL" "$C" --steps "$STEPS"
date -Is > "$C/started.txt"
SECONDS=0
$PFX "$OUT/tapa_sim_l1b" "$C/call.txt" > "$C/log.txt" 2>&1 && rc=0 || rc=$?
date -Is > "$C/finished.txt"
echo "l1b $CALL, $STEPS step(s): host exit $rc after $SECONDS s: $(tail -1 "$C/log.txt")"
[[ $rc == 0 ]] || exit $rc
$PY "$STUDY/card/l1b_read.py" "$C" "$RUNS/$CALL/emu"
