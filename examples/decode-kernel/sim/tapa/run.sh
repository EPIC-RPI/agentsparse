#!/usr/bin/env bash
# The kernel's TAPA graph (dk_top, sim/tapa/) in TAPA's software simulation: build it for
# toy-B and toy-D, run the software kernel's calls (inputs from sim/make_inputs.py, made
# below when IN lacks them), compare each with the emulator, write a run directory for the system check.
#
#   sim/tapa/run.sh [OUT]     (default OUT: $DK_WORK/tapa; tools from link/paths.sh)
#   IN (default OUT/in): the calls' inputs, written here by sim/make_inputs.py when missing
#   DK_ONLY=du: only the kernel program (sim/tapa/planted.sh); EXP: the RTL units' exports
#   (default OUT/../units, made by sim/export_units.sh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(dirname "$HERE")"
STUDY="$(dirname "$SIM")"
source "$STUDY/link/paths.sh"
OUT="${1:-$DK_WORK/tapa}"
IN="${IN:-$OUT/in}"
PY=$DK_PY
TAPA=$(command -v tapa)
mkdir -p "$OUT" "$IN"
CFGS="toyB toyD"; CALLS="b_p0 b_p1 b_p2 b_forced b_long b_edge d_p2 d_forced"
# the stand-in graphs' calls, with the arguments the study's threaded software kernel
# (sim/run.sh, not in this snapshot) made them with
mkin() { [[ -f $IN/in_$2/call.json ]] || "$PY" "$SIM/make_inputs.py" "$1" "$IN/in_$2" "${@:3}" > /dev/null; }
if [[ -n $CALLS ]]; then
  mkin toy-B b_p0 --probe 0 --steps 6 --seed 2; mkin toy-B b_p1 --probe 1 --steps 6 --seed 3
  mkin toy-B b_p2 --probe 2 --steps 8 --seed 7; mkin toy-B b_forced --probe 2 --steps 5 --forced --seed 4
  mkin toy-B b_long --probe 1 --steps 16 --seed 5
  mkin toy-D d_p2 --probe 2 --steps 3 --seed 1; mkin toy-D d_forced --probe 1 --steps 3 --forced --seed 2
fi
[[ ${DK_ONLY:-} == du ]] && CFGS="" && CALLS=""
# the stand-in graphs (P5 attention; lin4, d_qkv, kv_app and the memory side as stand-ins)
for c in $CFGS; do
  $PY "$STUDY/hw/tapa/gen_dk_top.py" "${c/toy/toy-}" > /dev/null
  $TAPA g++ -- -c "$HERE/mem_tasks.cpp" -std=c++17 -O2 -w -I"$HERE" -I"$SIM/cfg_mem/$c" \
      -I"$STUDY/hw/mem/hls" -I"$STUDY/hw/mem/tapa" -o "$OUT/mem_$c.o" \
      > "$OUT/build_mem_$c.log" 2>&1
  $TAPA g++ -- -c "$HERE/elem_tasks.cpp" -std=c++17 -O2 -w -I"$SIM/cfg/$c" \
      -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/elem/tapa" -o "$OUT/elem_$c.o" > "$OUT/build_elem_$c.log" 2>&1
  $TAPA g++ -- -c "$HERE/host.cpp" -std=c++17 -O2 -w -I"$HERE" -I"$STUDY/hw/tapa" -I"$SIM/cfg/$c" -I"$STUDY/hw/glue" \
      -I"$SIM" -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/seq" -I"$STUDY/hw/seq/gen" "-DDK_TOP_GEN=\"gen/dk_top_$c.h\"" \
      -o "$OUT/host_$c.o" > "$OUT/build_$c.log" 2>&1
  $TAPA g++ -- "$OUT/host_$c.o" "$OUT/mem_$c.o" "$OUT/elem_$c.o" -lpthread -o "$OUT/tapa_sim_$c" >> "$OUT/build_$c.log" 2>&1
done
# the kernel's rule-vector mode (sim/rules_elem.cpp, sim/rules_qkv.cpp): the real quantiser
# code driven at exact halves; the run directories below carry its vectors
PKG="$($PY -c 'import agentsparse, pathlib; print(pathlib.Path(agentsparse.__file__).parent / "flow/data/hls")')"
for c in ${RULE_CFGS:-toyB toyD}; do
  g++ -std=c++17 -O2 -w -I"$SIM/cfg/$c" -I"$STUDY/hw/elem/hls" \
      -I"$STUDY/hw/elem/hls/gen" -I"$PKG" "$SIM/rules_elem.cpp" -o "$OUT/rules_elem_$c"
  "$OUT/rules_elem_$c" 2 > "$OUT/rules_elem_$c.txt"
done
g++ -std=c++17 -O2 -w -I"$STUDY/hw/qkv/hls" -I"$STUDY/hw/qkv/hls/gen" -I"$PKG" \
    "$SIM/rules_qkv.cpp" -o "$OUT/rules_qkv_toyD"
"$OUT/rules_qkv_toyD" 2 > "$OUT/rules_qkv_toyD.txt"
# the kernel's edge point (system_toyB_edge.toml, system_toyD_unit_edge.toml: sigma not a
# power of two, embedding codes -128, every token a logit tie): toy-B here, toy-D with the
# real attention path below
[[ -n $CALLS ]] && $PY "$SIM/make_inputs.py" toy-B-edge "$IN/in_b_edge" --steps 4 --probe 2 --seed 6 > /dev/null
for name in $CALLS; do
  c=toyB; [[ $name == d_* ]] && c=toyD
  rm -rf "$OUT/out_$name"; mkdir -p "$OUT/out_$name"  # no stale summary
  "$OUT/tapa_sim_$c" "$IN/in_$name" "$OUT/out_$name" > "$OUT/out_$name/log.txt" 2>&1 || true
  echo "$c $name: $($PY "$SIM/check_sim.py" "$IN/in_$name" "$OUT/out_$name" | tail -1)"
done
# The kernel program (dk_kernel.cpp: one translation unit, every task real, the source tapa
# compile builds), checked against DkEmulatorUnit (system_toyD_unit.toml), at toy-D (E = 2)
# and toy-D1 (the same kernel with one engine serving both K/V ports: dk_seq's table KCFG 3,
# attn_rmux RMUX_E 1, d_qkv N_ENG 1), each with its host (host.cpp, DK_KERNEL_TU). The two
# RTL units are the framework's exports at their pins, Verilated (sim/export_units.sh).
EXP="${EXP:-$OUT/../units}"
"$SIM/export_units.sh" "$EXP" 3 > "$OUT/export_units.log" 2>&1 || { tail -3 "$OUT/export_units.log"; exit 1; }
ROBJ=(); RLIB=()
for X in "$EXP/attn_cm" "$EXP/l4eng_cm"; do
  read -r -a A <<< "$($PY -c "from agentsparse.export.tapapack import sim_args; print(' '.join(sim_args('$X')))")"
  n=$(basename "$X")
  $TAPA g++ -- -c "${A[0]}" -std=c++17 -O2 -w $(printf '%s\n' "${A[@]}" | grep '^-I' | tr '\n' ' ') \
      -o "$OUT/$n.o" > "$OUT/build_$n.log" 2>&1
  ROBJ+=("$OUT/$n.o"); RLIB+=($(printf '%s\n' "${A[@]:1}" | grep -v '^-I' | tr '\n' ' '))
done
# one copy of the Verilator runtime: every model's verilated*.o is the same source's object
RLIB=($(printf '%s\n' "${RLIB[@]}" | awk '{n=$0; sub(/.*\//,"",n); if (n ~ /^verilated.*\.o$/) { if (seen[n]++) next } print}'))
for c in toyD toyD1; do
  $PY "$STUDY/hw/tapa/gen_dk_top.py" kernel "${c/toy/toy-}" > /dev/null
  $TAPA g++ -- -c "$STUDY/hw/tapa/dk_kernel.cpp" -std=c++17 -O2 -w -DDK_SIM_TRACE \
      -I"$STUDY/hw/tapa/gen/kernel_$c" -I"$STUDY/hw/mem/hls" -I"$STUDY/hw/mem/tapa" \
      -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/qkv/hls" -I"$STUDY/hw/qkv/hls/gen" -I"$STUDY/hw/seq" \
      -I"$STUDY/hw/seq/gen" -I"$STUDY/hw/glue" -I"$EXP/attn_cm/tapa" -I"$EXP/l4eng_cm/tapa" \
      -o "$OUT/kernel_$c.o" > "$OUT/build_kernel_$c.log" 2>&1
  $TAPA g++ -- -c "$HERE/host.cpp" -std=c++17 -O2 -w -I"$HERE" -I"$STUDY/hw/tapa" -I"$SIM/cfg/$c" -I"$STUDY/hw/glue" \
      -I"$SIM" -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/seq" -I"$STUDY/hw/seq/gen" -DDK_KERNEL_TU \
      -o "$OUT/host_${c}u.o" > "$OUT/build_${c}u.log" 2>&1
  $TAPA g++ -- "$OUT/host_${c}u.o" "$OUT/kernel_$c.o" "${ROBJ[@]}" "${RLIB[@]}" \
      -o "$OUT/tapa_sim_${c}u" >> "$OUT/build_${c}u.log" 2>&1
done
# toy-Ds: toy-D with lin4 as its four called tasks (the l1b graph's form; lin4
# kernel_tasks.md), Verilated, on the same call as toy-D below
if [[ -z ${DK_ONLY:-} ]]; then
  SPLIT=1 SPLIT_CM=1 "$SIM/export_units.sh" "$EXP" 3 >> "$OUT/export_units.log" 2>&1 || { tail -3 "$OUT/export_units.log"; exit 1; }
  SOBJ=("$OUT/attn_cm.o"); SLIB=()
  for X in "$EXP/attn_cm" "$EXP/l4dec_cm" "$EXP/l4fork_cm" "$EXP/l4lane_cm" "$EXP/l4coll_cm"; do
    read -r -a A <<< "$($PY -c "from agentsparse.export.tapapack import sim_args; print(' '.join(sim_args('$X')))")"
    n=$(basename "$X")
    if [[ $n != attn_cm ]]; then
      $TAPA g++ -- -c "${A[0]}" -std=c++17 -O2 -w $(printf '%s\n' "${A[@]}" | grep '^-I' | tr '\n' ' ') \
          -o "$OUT/$n.o" > "$OUT/build_$n.log" 2>&1
      SOBJ+=("$OUT/$n.o")
    fi
    SLIB+=($(printf '%s\n' "${A[@]:1}" | grep -v '^-I' | tr '\n' ' '))
  done
  SLIB=($(printf '%s\n' "${SLIB[@]}" | awk '{n=$0; sub(/.*\//,"",n); if (n ~ /^verilated.*\.o$/) { if (seen[n]++) next } print}'))
  $PY "$STUDY/hw/tapa/gen_dk_top.py" kernel toy-Ds > /dev/null
  $TAPA g++ -- -c "$STUDY/hw/tapa/dk_kernel.cpp" -std=c++17 -O2 -w -DDK_SIM_TRACE \
      -I"$STUDY/hw/tapa/gen/kernel_toyDs" -I"$STUDY/hw/mem/hls" -I"$STUDY/hw/mem/tapa" \
      -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" \
      -I"$STUDY/hw/qkv/hls" -I"$STUDY/hw/qkv/hls/gen" -I"$STUDY/hw/seq" \
      -I"$STUDY/hw/seq/gen" -I"$STUDY/hw/glue" -I"$EXP/attn_cm/tapa" -I"$EXP/l4dec_cm/tapa" \
      -I"$EXP/l4fork_cm/tapa" -I"$EXP/l4lane_cm/tapa" -I"$EXP/l4coll_cm/tapa" \
      -o "$OUT/kernel_toyDs.o" > "$OUT/build_kernel_toyDs.log" 2>&1
  $TAPA g++ -- "$OUT/host_toyDu.o" "$OUT/kernel_toyDs.o" "${SOBJ[@]}" "${SLIB[@]}" \
      -o "$OUT/tapa_sim_toyDsu" > "$OUT/build_toyDsu.log" 2>&1
fi
MI="$SIM/make_inputs.py"
$PY "$MI" toy-D1-unit "$IN/in_d1u_p2" --steps 3 --probe 2 --seed 1 > /dev/null
rm -rf "$OUT/out_d1u_p2"; mkdir -p "$OUT/out_d1u_p2"
"$OUT/tapa_sim_toyD1u" "$IN/in_d1u_p2" "$OUT/out_d1u_p2" > "$OUT/out_d1u_p2/log.txt" 2>&1 || true
echo "toyD, E = 1 (DkEmulatorUnit, real attention) d1u_p2: $($PY "$SIM/check_sim.py" "$IN/in_d1u_p2" "$OUT/out_d1u_p2" | tail -1)"
$PY "$MI" toy-D-unit "$IN/in_du_p2" --steps 3 --probe 2 --seed 1 > /dev/null
$PY "$MI" toy-D-unit "$IN/in_du_forced" --steps 3 --probe 2 --seed 2 --forced > /dev/null
$PY "$MI" toy-D-unit "$IN/in_du_long" --steps 24 --probe 1 --seed 3 > /dev/null
$PY "$MI" toy-D-edge-unit "$IN/in_du_edge" --steps 3 --probe 2 --seed 1 > /dev/null
for name in du_p2 du_forced du_long du_edge; do
  rm -rf "$OUT/out_$name"; mkdir -p "$OUT/out_$name"  # no stale summary
  "$OUT/tapa_sim_toyDu" "$IN/in_$name" "$OUT/out_$name" > "$OUT/out_$name/log.txt" 2>&1 || true
  echo "toyD (DkEmulatorUnit, real attention) $name: $($PY "$SIM/check_sim.py" "$IN/in_$name" "$OUT/out_$name" | tail -1)"
done
if [[ -z ${DK_ONLY:-} ]]; then      # the split linear engine on the same calls
  for name in du_p2 du_long du_edge; do
    rm -rf "$OUT/out_s_$name"; mkdir -p "$OUT/out_s_$name"
    "$OUT/tapa_sim_toyDsu" "$IN/in_$name" "$OUT/out_s_$name" > "$OUT/out_s_$name/log.txt" 2>&1 || true
    echo "toyDs (split lin4; DkEmulatorUnit, real attention) $name: $($PY "$SIM/check_sim.py" "$IN/in_$name" "$OUT/out_s_$name" | tail -1)"
  done
fi
# a sparse long-context call (system_toyD_sparse.toml, DkEmulatorSparse): the same kernel
# binary; only the host's K/V buffers, kvtab templates and scalars differ
if [[ -z ${DK_ONLY:-} ]]; then
  $PY "$MI" toy-D-sparse "$IN/in_ds_p2" --steps ${SPARSE_STEPS:-4} --probe 2 --seed 1 > /dev/null
  rm -rf "$OUT/out_ds_p2"; mkdir -p "$OUT/out_ds_p2"
  SECONDS=0
  DK_WATCHDOG=3000 "$OUT/tapa_sim_toyDu" "$IN/in_ds_p2" "$OUT/out_ds_p2" > "$OUT/out_ds_p2/log.txt" 2>&1 || true
  echo "toyD sparse (DkEmulatorSparse, real attention) ds_p2, $SECONDS s: $($PY "$SIM/check_sim.py" "$IN/in_ds_p2" "$OUT/out_ds_p2" | tail -1)"
  DK_KERNEL_FILE="$OUT/tapa_sim_toyDu" DK_KERNEL_NAME="dk_top toy-D, TAPA software simulation of hw/tapa/dk_kernel.cpp" \
    $PY "$SIM/write_rundir.py" "$IN/in_ds_p2" "$OUT/out_ds_p2" "$OUT/run_tapa_ds_p2" \
    "$OUT/rules_elem_toyD.txt" "$OUT/rules_qkv_toyD.txt"
  echo "system check: asp bridge system check model/systems/system_toyD_sparse.toml $OUT/run_tapa_ds_p2 --out $OUT/check_ds_p2"
fi
rm -rf "$OUT/out_du_long_split"; mkdir -p "$OUT/out_du_long_split"
DK_SPLIT=12 "$OUT/tapa_sim_toyDu" "$IN/in_du_long" "$OUT/out_du_long_split" > "$OUT/out_du_long_split/log.txt" 2>&1 || true
echo "toyD (DkEmulatorUnit, real attention) du_long as two calls (12 + 12): $($PY "$SIM/check_sim.py" "$IN/in_du_long" "$OUT/out_du_long_split" | tail -1)"
DK_KERNEL_FILE="$OUT/tapa_sim_toyDu" DK_KERNEL_NAME="dk_top toy-D, TAPA software simulation of hw/tapa/dk_kernel.cpp" \
  $PY "$SIM/write_rundir.py" "$IN/in_du_p2" "$OUT/out_du_p2" "$OUT/run_tapa_du_p2" \
    "$OUT/rules_elem_toyD.txt" "$OUT/rules_qkv_toyD.txt"
echo "system check: asp bridge system check model/systems/system_toyD_unit.toml $OUT/run_tapa_du_p2 --out $OUT/check_du_p2"
DK_KERNEL_FILE="$OUT/tapa_sim_toyDu" DK_KERNEL_NAME="dk_top toy-D, TAPA software simulation of hw/tapa/dk_kernel.cpp" \
  $PY "$SIM/write_rundir.py" "$IN/in_du_edge" "$OUT/out_du_edge" "$OUT/run_tapa_du_edge" \
    "$OUT/rules_elem_toyD.txt" "$OUT/rules_qkv_toyD.txt"
echo "system check: asp bridge system check model/systems/system_toyD_unit_edge.toml $OUT/run_tapa_du_edge --out $OUT/check_du_edge"
[[ ${DK_ONLY:-} == du ]] && exit 0
# two calls back to back, every task's state kept (4 + 4 of the 8-step call)
rm -rf "$OUT/out_b_p2_split"; mkdir -p "$OUT/out_b_p2_split"
DK_SPLIT=4 "$OUT/tapa_sim_toyB" "$IN/in_b_p2" "$OUT/out_b_p2_split" > "$OUT/out_b_p2_split/log.txt" 2>&1 || true
echo "toyB b_p2 as two calls (4 + 4): $($PY "$SIM/check_sim.py" "$IN/in_b_p2" "$OUT/out_b_p2_split" | tail -1)"
DK_KERNEL_FILE="$OUT/tapa_sim_toyB" DK_KERNEL_NAME="dk_top toy-B stand-in graph, TAPA software simulation" \
  $PY "$SIM/write_rundir.py" "$IN/in_b_p2" "$OUT/out_b_p2" "$OUT/run_tapa_b_p2" "$OUT/rules_elem_toyB.txt"
echo "system check: asp bridge system check model/systems/system_toyB.toml $OUT/run_tapa_b_p2 --out $OUT/check_b_p2"
