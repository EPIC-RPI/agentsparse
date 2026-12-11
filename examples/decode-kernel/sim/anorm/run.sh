#!/usr/bin/env bash
# d_anorm's task bench in g++ at the three configurations' sizes: cases from the emulator's
# attn_norm and the error rules (gen_anorm.py), every output word and done token compared
# (tb_anorm.cpp); then three planted faults in a copy of the core, each of which must fail.
#   sim/anorm/run.sh [OUT]      (default OUT: $DK_WORK/anorm)
# The same bench under Vitis HLS (C simulation, synthesis, C/RTL co-simulation): hls.tcl.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SIM="$(dirname "$HERE")"; STUDY="$(dirname "$SIM")"
source "$STUDY/link/paths.sh"
OUT="${1:-$DK_WORK/anorm}"; mkdir -p "$OUT/mut"
PY=$DK_PY
PKG="$($PY -c 'import agentsparse, pathlib; print(pathlib.Path(agentsparse.__file__).parent / "flow/data/hls")')"
build() {  # glue-dir cfg kv e out
  g++ -std=c++17 -O2 -w -DAN_KV=$3 -DAN_E=$4 -I"$HERE" -I"$1" -I"$SIM/cfg/$2" \
      -I"$STUDY/hw/elem/hls" -I"$STUDY/hw/elem/hls/gen" -I"$PKG" \
      "$HERE/tb_anorm.cpp" "$HERE/d_anorm_top.cpp" -o "$5"
}
fails=0
for x in "toy-B toyB 2 1" "toy-D toyD 2 2" "l1b l1b 8 2"; do
  set -- $x
  $PY "$HERE/gen_anorm.py" $1 "$OUT/cases_$2.txt" > /dev/null
  build "$STUDY/hw/glue" $2 $3 $4 "$OUT/tb_$2" && r=$("$OUT/tb_$2" "$OUT/cases_$2.txt" | tail -1) || r="$r (FAILED)"
  echo "$1: $r"; [[ $r == *"15 of 15 cases exact" ]] || fails=$((fails + 1))
done
i=0
for m in 's/const fb_t t = fmul_z(sigma, recip_own(i2f_own(den)));/const fb_t t = recip_own(i2f_own(den));/' \
         's/frame = frame || beats != G_Q \* qb;/frame = frame || beats < G_Q * qb;/' \
         's/zero_den = zero_den || den == 0;/zero_den = zero_den;/'; do
  i=$((i + 1)); cp "$STUDY/hw/glue/d_small.h" "$OUT/mut/d_small.h"; sed -i "$m" "$OUT/mut/d_small.h"
  if cmp -s "$STUDY/hw/glue/d_small.h" "$OUT/mut/d_small.h"; then echo "planted $i: NOT PLANTED"; fails=$((fails + 1)); continue; fi
  build "$OUT/mut" toyD 2 2 "$OUT/tb_mut" && r=$("$OUT/tb_mut" "$OUT/cases_toyD.txt" | tail -1)
  if [[ $r == *"15 of 15"* ]]; then echo "planted $i: NOT CAUGHT"; fails=$((fails + 1)); else echo "planted $i: caught ($r)"; fi
done
echo "d_anorm bench: $fails not as wanted"; [[ $fails == 0 ]]
