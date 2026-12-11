#!/usr/bin/env bash
# RTL co-simulation (TAPA's bench, xsim) of calls of a packed kernel .xo, the diagnostic
# bench first: for each call
#   1. the host with DK_BITSTREAM=<xo> for a short time, only to have TAPA prepare the call
#      (its directory with config.json and the buffers);
#   2. sim/tapa/cosim_diag.py on that directory: progress lines, and a STALL verdict with
#      every FIFO's traffic when the kernel stops (minutes, where TAPA's own bench says
#      nothing until the end);
#   3. only when the kernel finished there: TAPA's own bench through the host, to the end,
#      and the comparison with the reference (sim/check_sim.py, or sim/check_fault.py when
#      the call has a clean twin: "NAME:TWIN").
# Run the whole script under ONE vendor slot (one queue wait for all its calls):
#   asp slots run --kind synth --mem-gb 6 --name NAME -- sim/tapa/cosim.sh XO HOSTBIN IN OUT CALL...
# HOSTBIN: the software simulation's host of the same configuration (sim/tapa/run_m.sh);
# IN: the directory of the calls' inputs (in_<call>); OUT/<call>: the run. Script runs, not
# records. T_PREP (150 s), T_RUN (3600 s): the time limits of steps 1 and 3;
# DIAG_ARGS: more options for cosim_diag.py (e.g. "--dump K_stat_sb_0").
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(dirname "$HERE")"
XO=$1; BIN=$2; IN=$3; OUT=$4; shift 4
source "$(dirname "$SIM")/link/paths.sh"
PY=$DK_PY
source "$XILINX_ROOT/Vivado/2023.2/settings64.sh" > /dev/null 2>&1
reap() {  # the co-simulation TAPA started for call directory $1 (its own process group): stopped by PID
  local q g
  for q in $(pgrep -u "$USER" -f "config-path=$1/config.json"); do
    g=$(ps -o pgid= -p "$q" | tr -d ' '); [[ -n $g ]] && kill -TERM -- "-$g" 2>/dev/null
  done
}
mkdir -p "$OUT"
for spec in "$@"; do
  c=${spec%%:*}; twin=""; [[ $spec == *:* ]] && twin=${spec#*:}
  HA=("$IN/in_$c")
  # a call of card/l1b_call.py (the host sim/tapa/host_l1b.cpp): CALL is its call.txt; the
  # buffers the host writes back go where call.txt says, and the comparison is the
  # caller's (card/l1b_read.py)
  ctxt=""; [[ -f $spec ]] && { ctxt=$spec; c=$(basename "$(dirname "$spec")"); HA=("$spec"); }
  D="$OUT/$c"; rm -rf "$D"; mkdir -p "$D/prep" "$D/run"
  [[ -z $ctxt ]] && HA+=("$D/prep")
  echo "== $c: $(date +%T)"
  # 1. the call prepared (the host is stopped once the bench exists: its own child, by PID)
  DK_BITSTREAM=$XO DK_WATCHDOG=100000 setsid "$BIN" "${HA[@]}" > "$D/prep/log.txt" 2>&1 &
  hp=$!
  cd=""
  for _ in $(seq "${T_PREP:-150}"); do
    cd=$(grep -o "/tmp/tapa-fast-cosim[^/ ]*" "$D/prep/log.txt" 2>/dev/null | sort -u | head -1)
    [[ -n $cd && -f $cd/config.json ]] && break
    kill -0 $hp 2>/dev/null || break
    sleep 1
  done
  sleep 15   # the buffers follow config.json
  kill -TERM -- -$hp 2>/dev/null; sleep 2; kill -KILL -- -$hp 2>/dev/null; wait $hp 2>/dev/null  # its own session
  [[ -n $cd ]] && reap "$cd"
  if [[ -z $cd || ! -f $cd/config.json ]]; then
    echo "$c: TAPA prepared no call directory (see $D/prep/log.txt)"; continue
  fi
  # 2. the diagnostic bench
  $PY "$HERE/cosim_diag.py" "$cd" "$XO" "$D/diag" --trace ${DIAG_ARGS:-} > "$D/diag.txt" 2>&1
  rc=$?
  echo "$c: diagnostic bench exit $rc: $(grep -c ' cmd port ' "$D/diag/diag.log") commands, $(tail -1 "$D/diag.txt")"
  if [[ $rc != 0 ]]; then
    grep -A200 "STALL\|cycle limit" "$D/diag.txt" | head -80
    continue
  fi
  grep "DIAG cyc=" "$D/diag/diag.log" | tail -1 | cut -c1-200
  [[ -n ${DIAG_ONLY:-} ]] && continue   # l1b: TAPA's own bench cannot start it (F32)
  # 3. TAPA's own bench through the host
  SECONDS=0
  [[ -z $ctxt ]] && HA[1]="$D/run"
  DK_BITSTREAM=$XO DK_WATCHDOG=${T_RUN:-3600} timeout "${T_RUN:-3600}" "$BIN" "${HA[@]}" > "$D/run/log.txt" 2>&1
  rc=$?
  if [[ -n $ctxt ]]; then
    res=$(tail -1 "$D/run/log.txt")
  elif [[ -n $twin ]]; then
    res=$($PY "$SIM/check_fault.py" "$IN/in_$c" "$D/run" "$twin" 2>&1 | tail -2 | tr '\n' ' ')
  else
    res=$($PY "$SIM/check_sim.py" "$IN/in_$c" "$D/run" 2>&1 | tail -1)
  fi
  echo "$c: TAPA's bench exit $rc after $SECONDS s: $res"
done
echo "== done: $(date +%T)"
