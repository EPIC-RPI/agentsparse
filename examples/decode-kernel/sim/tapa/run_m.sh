#!/usr/bin/env bash
# The kernel program in l1b's structure at toy size (toy-Dm: toy-D with the 32-master map,
# sba / sbb behind dk-mem's sb_rd / sb_rw, dk_seq's status block through sb_rw, and
# lin4 as its four called tasks at NP = 3) in TAPA's software simulation, on the calls of
# sim/tapa/run.sh's toy-D kernel, checked against the same references (DkEmulatorUnit,
# DkEmulatorSparse); and its shallow twin (response streams of depth 2), which must not end
# (kernel contract 3.10's depth requirement).
#
#   sim/tapa/run_m.sh OUT        OUT/tapa_sim_toyDu is the toy-Dm binary (so that
#                                sim/tapa/faults.sh OUT with CFGS=toy-D runs the error path
#                                on it); IN (default OUT/in): the calls' inputs
#   SHALLOW_CALLS: the calls of the shallow twin (default du_p2 du_forced); SHALLOW_TRIES (3); TRIES (10);
#   KFLAGS: extra flags of the kernel program (e.g. -DGL_DEFECT=1, a planted glue fault)
set -euo pipefail
# PFX: a prefix of every simulation run (a TAPA software simulation spins a thread a task:
# on a shared host e.g. PFX="nice -n 19 taskset -c 8-15")
PFX="${PFX:-nice -n 19}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(dirname "$HERE")"
STUDY="$(dirname "$SIM")"
OUT="$1"
IN="${IN:-$OUT/in}"
source "$STUDY/link/paths.sh"
PY=$DK_PY
TAPA=$(command -v tapa)
mkdir -p "$OUT" "$IN"
if [[ -z ${NO_BUILD:-} ]]; then      # NO_BUILD=1: the binaries of an earlier run
PKG="$($PY -c 'import agentsparse, pathlib; print(pathlib.Path(agentsparse.__file__).parent / "flow/data/hls")')"
g++ -std=c++17 -O2 -w -I"$SIM/cfg/toyD" -I"$STUDY/hw/elem/hls" \
    -I"$STUDY/hw/elem/hls/gen" -I"$PKG" "$SIM/rules_elem.cpp" -o "$OUT/rules_elem_toyD"
"$OUT/rules_elem_toyD" 2 > "$OUT/rules_elem_toyD.txt"
g++ -std=c++17 -O2 -w -I"$STUDY/hw/qkv/hls" -I"$STUDY/hw/qkv/hls/gen" -I"$PKG" \
    "$SIM/rules_qkv.cpp" -o "$OUT/rules_qkv_toyD"
"$OUT/rules_qkv_toyD" 2 > "$OUT/rules_qkv_toyD.txt"
EXP="${EXP:-$OUT/../units_cm}"   # not the compile's exports: a different key re-exports
SPLIT=1 SPLIT_CM=1 "$SIM/export_units.sh" "$EXP" 3 > "$OUT/export_units.log" 2>&1 || { tail -3 "$OUT/export_units.log"; exit 1; }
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
for c in toyDm toyDmshallow; do
  n=${c/toyDm/toy-Dm}; n=${n/shallow/-shallow}
  $PY "$STUDY/hw/tapa/gen_dk_top.py" kernel "$n" > /dev/null
  G="$STUDY/hw/tapa/gen/kernel_$c"
  $TAPA g++ -- -c "$STUDY/hw/tapa/dk_kernel.cpp" -std=c++17 -O2 -w -DDK_SIM_TRACE ${KFLAGS:-} \
      -I"$G" -I"$STUDY/hw/mem/hls" -I"$STUDY/hw/mem/tapa" \
      -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/qkv/hls" -I"$STUDY/hw/qkv/hls/gen" -I"$STUDY/hw/seq" \
      -I"$STUDY/hw/seq/gen" -I"$STUDY/hw/glue" -I"$EXP/attn_cm/tapa" -I"$EXP/l4dec_cm/tapa" \
      -I"$EXP/l4fork_cm/tapa" -I"$EXP/l4lane_cm/tapa" -I"$EXP/l4coll_cm/tapa" \
      -o "$OUT/kernel_$c.o" > "$OUT/build_kernel_$c.log" 2>&1 || { grep -m5 "error" "$OUT/build_kernel_$c.log"; exit 1; }
done
# the host: the merged params.h of toy-Dm selects the small-buffer form (DK_SB)
$TAPA g++ -- -c "$HERE/host.cpp" -std=c++17 -O2 -w -I"$HERE" -I"$STUDY/hw/tapa/gen/kernel_toyDm" -I"$STUDY/hw/glue" \
    -I"$SIM" -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
    -I"$STUDY/hw/seq" -I"$STUDY/hw/seq/gen" -DDK_KERNEL_TU \
    -o "$OUT/host_toyDm.o" > "$OUT/build_host_toyDm.log" 2>&1 || { grep -m5 "error" "$OUT/build_host_toyDm.log"; exit 1; }
$TAPA g++ -- "$OUT/host_toyDm.o" "$OUT/kernel_toyDm.o" "${SOBJ[@]}" "${SLIB[@]}" \
    -o "$OUT/tapa_sim_toyDu" > "$OUT/build_toyDm.log" 2>&1
$TAPA g++ -- "$OUT/host_toyDm.o" "$OUT/kernel_toyDmshallow.o" "${SOBJ[@]}" "${SLIB[@]}" \
    -o "$OUT/tapa_sim_toyDmshallow" > "$OUT/build_toyDmshallow.log" 2>&1
fi
[[ -n ${BUILD_ONLY:-} ]] && exit 0
MI="$SIM/make_inputs.py"
$PY "$MI" toy-D-unit "$IN/in_du_p2" --steps 3 --probe 2 --seed 1 > /dev/null
$PY "$MI" toy-D-unit "$IN/in_du_1" --steps 1 --probe 2 --seed 1 > /dev/null
$PY "$MI" toy-D-unit "$IN/in_du_forced" --steps 3 --probe 2 --seed 2 --forced > /dev/null
$PY "$MI" toy-D-unit "$IN/in_du_long" --steps 24 --probe 1 --seed 3 > /dev/null
$PY "$MI" toy-D-edge-unit "$IN/in_du_edge" --steps 3 --probe 2 --seed 1 > /dev/null
$PY "$MI" toy-D-sparse "$IN/in_ds_p2" --steps ${SPARSE_STEPS:-4} --probe 2 --seed 1 > /dev/null
for name in du_1 du_p2 du_forced du_long du_edge ds_p2; do
  rm -rf "$OUT/out_$name"; mkdir -p "$OUT/out_$name"
  DK_WATCHDOG=3000 $PFX "$OUT/tapa_sim_toyDu" "$IN/in_$name" "$OUT/out_$name" > "$OUT/out_$name/log.txt" 2>&1 || true
  echo "toyDm $name: $($PY "$SIM/check_sim.py" "$IN/in_$name" "$OUT/out_$name" | tail -1)"
done
rm -rf "$OUT/out_du_long_split"; mkdir -p "$OUT/out_du_long_split"
DK_SPLIT=12 DK_WATCHDOG=3000 $PFX "$OUT/tapa_sim_toyDu" "$IN/in_du_long" "$OUT/out_du_long_split" > "$OUT/out_du_long_split/log.txt" 2>&1 || true
echo "toyDm du_long as two calls (12 + 12): $($PY "$SIM/check_sim.py" "$IN/in_du_long" "$OUT/out_du_long_split" | tail -1)"
# The shallow twin: every response stream of the two masters at depth 2. Since the N1 round
# it is expected to END (project lead's decision, 2026-11-30; the study's design log): dk-qkv cfc807f's
# d_qkv reads its kvtab (S40) before S16, which removed the cycle through t_rd's response
# stream that the twin used to close (0 of 20 runs deadlocked on du_p2, du_forced and ds_p2;
# du_long ended twice under a 9,000 s watchdog). Contract 3.10's response depths now rest on
# their derivation (dk_pack.sb_rsp_words), not on a deadlock witness. The twin still runs
# (SHALLOW_TRIES a call, a deadlock is reported, not failed: a graph change that brings a
# cycle back shows here first), and the kernel with the required depths is run TRIES times
# on the same call and must end every time.
# The watchdog is wall time, not progress: a niced run slower than it reads as a hang. A
# toy-Dm du_p2 takes about 5 min on eight niced cores of a busy host, so the default is
# 1,800 s (600 s let loaded runs of the required depths "not end").
TRIES=${TRIES:-10}; bad=0
for name in ${SHALLOW_CALLS:-du_p2 du_forced}; do
  dead=0; full=0; ended=0
  for i in $(seq "${SHALLOW_TRIES:-3}"); do
    rm -rf "$OUT/outsh_$name"; mkdir -p "$OUT/outsh_$name"
    DK_WATCHDOG=${SHALLOW_WATCHDOG:-1800} $PFX "$OUT/tapa_sim_toyDmshallow" "$IN/in_$name" "$OUT/outsh_$name" > "$OUT/outsh_$name/log.txt" 2>&1 || true
    if grep -q "^deadlock 1" "$OUT/outsh_$name/summary.txt" 2>/dev/null; then dead=$((dead + 1)); else ended=$((ended + 1)); fi
  done
  for i in $(seq "$TRIES"); do
    rm -rf "$OUT/outfd_$name"; mkdir -p "$OUT/outfd_$name"
    DK_WATCHDOG=${SHALLOW_WATCHDOG:-1800} $PFX "$OUT/tapa_sim_toyDu" "$IN/in_$name" "$OUT/outfd_$name" > "$OUT/outfd_$name/log.txt" 2>&1 || true
    grep -q "^deadlock 0" "$OUT/outfd_$name/summary.txt" 2>/dev/null || full=$((full + 1))
  done
  [[ $dead != 0 ]] && echo "toyDm-shallow $name: NOTE: the shallow twin did not end in $dead of ${SHALLOW_TRIES:-3} runs (a cycle at depth 2 is back, or the watchdog is too short: read outsh_$name/log.txt)"
  if [[ $full == 0 ]]; then
    echo "toyDm-shallow $name: shallow twin ended in $ended of ${SHALLOW_TRIES:-3}; the required depths: $TRIES of $TRIES runs end"
  else
    echo "toyDm-shallow $name: FAIL: the required depths did not end in $full of $TRIES runs"; bad=$((bad + 1))
  fi
done
echo "shallow twin: $bad call(s) not as wanted"
[[ $bad == 0 ]]
