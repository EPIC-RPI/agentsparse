#!/usr/bin/env bash
# Planted faults that every check once passed (a review): each is planted
# in a scratch copy of this study's sim tree, the toy-D graph with the real attention path
# is rebuilt from the copy (sim/tapa/run.sh, DK_ONLY=du) and its calls re-run; the fault
# must make the named check fail. "none" is the control: the unchanged copy passes all.
#
#   sim/tapa/planted.sh [OUT]   (default OUT: $DK_WORK/planted)
#
# fault      planted in                              must fail
# rne        dk-elem and dk-qkv rne_own: halves      the system check of du_p2 (the run's rule
#            away from zero                          vectors, sim/rules_*.cpp)
# anorm      d_anorm: (acc x sigma) x recip          du_edge (sigma not a power of two)
# argmax     d_argmax: a tie to the higher id        du_edge (two equal head rows)
# emb        d_embed: code -128 read as -127         du_edge (embedding codes of -128)
# lin4rows   lin4's collector (in the clone it is    du_p2's done-token line (sim/check_sim.py
#            exported from): one row too many in     on the host's trace of the done bus)
#            RUN's done token
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDY="$(dirname "$(dirname "$HERE")")"
source "$STUDY/link/paths.sh"
OUT="${1:-$DK_WORK/planted}"
UNITS="${UNITS:-$DK_WORK/units}"   # the clean exports (sim/export_units.sh)
PY=$DK_PY
ASP=$(command -v asp)
mkdir -p "$OUT"
fails=0
for f in ${FAULTS:-none rne anorm argmax emb lin4rows}; do
  T="$OUT/tree_$f"; O="$OUT/$f"
  rm -rf "$T" "$O"; mkdir -p "$T" "$O"
  (cd "$STUDY" && cp -r sim hw model link "$T/")
  $PY - "$T" "$f" <<'P' || { echo "$f: the fault's pattern was not found"; fails=$((fails + 1)); continue; }
import sys, pathlib
t, f = pathlib.Path(sys.argv[1]), sys.argv[2]
def sub(path, a, b):
    p = t / path
    s = p.read_text()
    assert s.count(a) == 1, (path, a)
    p.write_text(s.replace(a, b))
if f == "rne":
    for d in ("elem", "qkv"):
        sub(f"hw/{d}/hls/dk_own.h", "#if DEFECT == 2\n  const bool up = fr >= half;",
            "#if 1\n  const bool up = fr >= half;")
elif f == "anorm":
    sub("hw/glue/d_small.h", "const fb_t o = fmul_z(i2f_own(acc[c0 + l]), t);",
        "const fb_t o = fmul_z(fmul_z(i2f_own(acc[c0 + l]), sigma), recip_own(i2f_own(den)));")
elif f == "argmax":
    sub("hw/elem/hls/d_argmax.h", "(ka == kb && ia < ib)", "(ka == kb && ia > ib)")
elif f == "emb":
    sub("hw/glue/d_small.h", "const fb_t v = fmul_z(i2f_own((HLS_INT(64))code), t);",
        "const fb_t v = fmul_z(i2f_own(code == -128 ? (HLS_INT(64))-127 : (HLS_INT(64))code), t);")
elif f == "lin4rows":
    pass    # planted in the clone of lin4 the engine is exported from (below)
P
  E="$UNITS"
  if [[ $f == lin4rows ]]; then   # the engine exported again, from a clone with the fault
    E="$O/units"; mkdir -p "$E"; cp -r "$UNITS/attn_cm" "$UNITS/attn_rtl" "$E/"
    # exported for run.sh too: its own call of export_units.sh must find this export
    # current (the fault is part of its key), not replace it by a clean one
    export L4_MUTATE="hw/rtl/l4_cout.sv|s/stub_out ? '0 : rows_q;/stub_out ? '0 : rows_q + RCNT_W'(1);/"
    "$T/sim/export_units.sh" "$E" 3 > "$O/export.log" 2>&1 || { echo "$f: the export with the fault failed"; unset L4_MUTATE; fails=$((fails + 1)); continue; }
  fi
  IN="$O/in" EXP="$E" RULE_CFGS=toyD DK_ONLY=du ASP_SLOT_POLICY=wait "$T/sim/tapa/run.sh" "$O" > "$O/run.log" 2>&1
  unset L4_MUTATE
  # the fault must be in the RTL the kernel was built from, or the run says nothing
  if [[ $f == lin4rows ]] && ! grep -q "rows_q + RCNT_W'(1);" "$E/l4eng_cm/rtl/l4_cout.sv"; then
    echo "planted $f: NOT PLANTED (the built engine's l4_cout.sv does not hold the fault)"
    fails=$((fails + 1)); continue
  fi
  ( cd "$STUDY" && ASP_SLOT_POLICY=wait $ASP bridge system check model/systems/system_toyD_unit.toml \
      "$O/run_tapa_du_p2" --no-record --out "$O/syscheck" > "$O/syscheck.log" 2>&1 )
  sc=$?
  p2=$(grep "du_p2:" "$O/run.log" | grep -c "SIM PASS")
  edge=$(grep "du_edge:" "$O/run.log" | grep -c "SIM PASS")
  dtok=$($PY "$T/sim/check_sim.py" "$O/in/in_du_p2" "$O/out_du_p2" | grep -c "^EQUAL *done tokens")
  # the graph was built and both calls ran to a verdict (a build failure is not a catch)
  ran=$(grep -cE "du_(p2|edge): SIM (PASS|FAIL)" "$O/run.log")
  only=$($PY "$T/sim/check_sim.py" "$O/in/in_du_p2" "$O/out_du_p2" 2>/dev/null | grep -c "^DIFFERS")
  got="du_p2 $([[ $p2 == 1 ]] && echo PASS || echo FAIL), du_edge $([[ $edge == 1 ]] && echo PASS || echo FAIL), system check exit $sc"
  case $f in
    none)     ok=$([[ $p2 == 1 && $edge == 1 && $sc == 0 ]] && echo 1 || echo 0); want="everything passes";;
    rne)      ok=$([[ $sc != 0 ]] && grep -q "rounding rule differs" "$O/syscheck.log" && echo 1 || echo 0); want="the system check fails on the rule vectors";;
    lin4rows) ok=$([[ $ran == 2 && $p2 == 0 && $dtok == 0 && $only == 1 ]] && echo 1 || echo 0); want="du_p2 fails on its done tokens only";;
    *)        ok=$([[ $ran == 2 && $edge == 0 && $p2 == 1 ]] && echo 1 || echo 0); want="du_edge fails, du_p2 passes";;
  esac
  [[ $ok == 1 ]] || fails=$((fails + 1))
  if [[ $f == none ]]; then echo "control (nothing planted): $([[ $ok == 1 ]] && echo PASS || echo FAIL) ($got)"
  else echo "planted $f: $([[ $ok == 1 ]] && echo CAUGHT || echo "NOT CAUGHT") (want: $want; got: $got)"; fi
done
echo "planted faults: $fails not as wanted"
[[ $fails == 0 ]]
