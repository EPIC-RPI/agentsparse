#!/usr/bin/env bash
# The error path through the composed TAPA graph at toy-D with the real attention path, at
# E = 2 (dk_top_toyDu) and E = 1 (dk_top_toyD1u, one engine serving both K/V ports), both
# built by sim/tapa/run.sh: one injected error per unit class and cases of two errors
# (sim/make_inputs.py FAULTS, joined by '+'), each run beside its clean twin (the same call
# without the error) and checked against the kernel's dk_graph (sim/check_fault.py). A run
# that does not end within the timeout is a failure (a hang). The watchdog (DK_WATCHDOG, seconds) defaults to
# 300 at 16 or more CPUs and scales as 16 / CPUs below: a clean 3-step call takes 47 s on 16, 335 s on 8.
#
#   sim/tapa/faults.sh [OUT]     (default OUT: $DK_WORK/tapa, sim/tapa/run.sh's)
set -uo pipefail
PFX="${PFX:-nice -n 19}"   # a prefix of every simulation run (e.g. "nice -n 19 taskset -c 8-15")
NCPU=$($PFX nproc); WD=${DK_WATCHDOG:-$(( NCPU >= 16 ? 300 : 300 * 16 / NCPU ))}
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(dirname "$HERE")"
source "$(dirname "$SIM")/link/paths.sh"
OUT="${1:-$DK_WORK/tapa}"
IN="${IN:-$OUT/in}"
PY=$DK_PY
# one per unit class; then two errors: in different phases (the earlier phase's is
# recorded), in one phase (the earlier-issued command's), in different steps, and the
# kv_bytes scalar cut (the appender's 5 and the router's 9 in one phase)
CASES="${CASES:-scalars kv_cap e_rd d_norm lin4 kv_app attn_rmux attn d_norm+lin4 kv_app+attn e_rd+attn_rmux kv_bytes}"
fails=0; n=0
for cfg in ${CFGS:-toy-D toy-D1}; do
  BIN="$OUT/tapa_sim_${cfg/-/}u"; t=${cfg/toy-/}
  [[ -x $BIN ]] || { echo "no $BIN: run sim/tapa/run.sh first"; exit 2; }
  for f in $CASES; do
    k=${f//+/_}; n=$((n + 1))
    extra=(); [[ $f == *e_rd* ]] && extra=(--forced)
    $PY "$SIM/make_inputs.py" $cfg-unit "$IN/in_f${t}_$k" --steps 3 --probe 1 --seed 5 --fault $f > /dev/null
    $PY "$SIM/make_inputs.py" $cfg-unit "$IN/in_c${t}_$k" --steps 3 --probe 1 --seed 5 "${extra[@]}" > /dev/null
    for x in f c; do
      rm -rf "$OUT/out_$x${t}_$k"; mkdir -p "$OUT/out_$x${t}_$k"
      DK_WATCHDOG=$WD timeout $(( WD * 3 )) $PFX "$BIN" "$IN/in_$x${t}_$k" "$OUT/out_$x${t}_$k" > "$OUT/out_$x${t}_$k/log.txt" 2>&1
      rc=$?; [[ $rc == 124 ]] && echo "$f ($x, $cfg): TIMEOUT (a hang)"
    done
    $PY "$SIM/check_fault.py" "$IN/in_f${t}_$k" "$OUT/out_f${t}_$k" "$OUT/out_c${t}_$k" > "$OUT/out_f${t}_$k/check.txt" 2>&1 || fails=$((fails + 1))
    grep -v "^OK" "$OUT/out_f${t}_$k/check.txt"
  done
done
echo "error-path runs: $((n - fails)) of $n pass"
[[ $fails == 0 ]]
