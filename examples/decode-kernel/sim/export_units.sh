#!/usr/bin/env bash
# The kernel's two RTL units as TAPA tasks, exported by the framework into OUT:
#   attn_cm, attn_rtl      the attention unit attn_k (hw/attn/) as attn_task
#                          (asp export cmodel | rtl --wrap tapa)
#   l4eng_cm, l4eng_rtl    the linear engine l4_eng (hw/lin4/) as l4_eng_task, detached, one
#                          weight FIFO a lane, at NP = the kernel's weight ports (--set NP=3 at toy-D)
# cmodel: the Verilated RTL for TAPA's software simulation; rtl (--inline): what asp export
# pack puts in the kernel's .xo (each unit's macros prefixed by its top).
#
# Each unit is exported from its study-shaped copy (sim/study_view.py) of this tree. In the
# source studies this script cloned each unit's repository at its pinned commit (the pins are
# in sim/seq/study.toml); this tree holds the files of those pins, so the copy is the pin's.
#
# With SPLIT=1 also lin4's split engine:
#   l4dec_rtl, l4fork_rtl, l4lane_rtl, l4coll_rtl   l4_tdec, l4_tfork, l4_tlane, l4_tcoll as
#                          the called tasks lin4_dec, lin4_fork, lin4_lane, lin4_coll
#   l4dec_cm ..            their Verilated models, when SPLIT_CM=1 (the software simulation)
#
#   sim/export_units.sh OUT [NP]                 (NP default 3)
#   L4_MUTATE='FILE|SED' sim/export_units.sh ... a planted fault in lin4's copy (sim/tapa/planted.sh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDY="$(dirname "$HERE")"
OUT=$1; NP=${2:-3}
source "$STUDY/link/paths.sh"
export ASP_SLOT_POLICY=wait
CXX=${DK_CXX:-$(command -v g++)}
# the key of an export: the unit's files in this tree (and the framework's version)
key() { (cd "$STUDY" && find "$@" -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
FW=$("$DK_PY" -c 'import agentsparse; print(getattr(agentsparse, "__version__", "?"))')
view() { rm -rf "$2"; "$DK_PY" "$HERE/study_view.py" "$1" "$2" > /dev/null; }
mkdir -p "$OUT"

# attn_k
KEY_A="attn $(key hw/attn model/attn sim/attn) fw=$FW"
if [[ ! -f $OUT/attn_rtl/manifest.json || "$(cat "$OUT/attn_base.txt" 2>/dev/null)" != "$KEY_A" ]]; then
  rm -rf "$OUT/attn_cm" "$OUT/attn_rtl" "$OUT/attn_base.txt"
  view attn "$OUT/attn_view"
  ( cd "$OUT/attn_view" && export ASP_BUILD_DIR="$OUT/build_attn" \
    && asp export cmodel attn_k --wrap tapa --task attn_task --cxx "$CXX" --out "$OUT/attn_cm" \
    && asp export rtl attn_k --wrap tapa --task attn_task --inline --out "$OUT/attn_rtl" ) \
    > "$OUT/export_attn.log" 2>&1 || { tail -5 "$OUT/export_attn.log"; exit 1; }
  echo "$KEY_A" > "$OUT/attn_base.txt"
fi

# l4_eng
KEY_L="lin4 $(key hw/lin4 model/lin4 sim/lin4) NP=$NP fw=$FW ${L4_MUTATE:-}"
if [[ ! -f $OUT/l4eng_rtl/manifest.json || "$(cat "$OUT/l4eng_base.txt" 2>/dev/null)" != "$KEY_L" ]]; then
  rm -rf "$OUT/l4eng_cm" "$OUT/l4eng_rtl" "$OUT/l4eng_base.txt"
  view lin4 "$OUT/lin4_view"
  ( cd "$OUT/lin4_view" && export ASP_BUILD_DIR="$OUT/build_lin4" \
    && { [[ -z ${L4_MUTATE:-} ]] || { f=${L4_MUTATE%%|*}; cp "$f" "$f.orig"; sed -i "${L4_MUTATE#*|}" "$f"; \
           if cmp -s "$f" "$f.orig"; then rm -f "$f.orig"; echo "L4_MUTATE changed nothing in $f"; false; \
           else rm -f "$f.orig"; fi; }; } \
    && asp export cmodel l4_eng --wrap tapa --task l4_eng_task --detached --stream w=wb \
         --set NP="$NP" --cxx "$CXX" --out "$OUT/l4eng_cm" \
    && asp export rtl l4_eng --wrap tapa --task l4_eng_task --detached --stream w=wb \
         --set NP="$NP" --inline --out "$OUT/l4eng_rtl" ) \
    > "$OUT/export_l4eng.log" 2>&1 || { tail -5 "$OUT/export_l4eng.log"; exit 1; }
  echo "$KEY_L" > "$OUT/l4eng_base.txt"
fi

# the split engine
if [[ -n ${SPLIT:-} ]]; then
  KEY_S="lin4 $(key hw/lin4 model/lin4 sim/lin4) NP=$NP fw=$FW cm=${SPLIT_CM:-}"
  if [[ ! -f $OUT/l4coll_rtl/manifest.json || "$(cat "$OUT/l4split_base.txt" 2>/dev/null)" != "$KEY_S" ]]; then
    rm -rf "$OUT"/l4dec_cm "$OUT"/l4fork_cm "$OUT"/l4lane_cm "$OUT"/l4coll_cm \
           "$OUT"/l4dec_rtl "$OUT"/l4fork_rtl "$OUT"/l4lane_rtl "$OUT"/l4coll_rtl "$OUT/l4split_base.txt"
    view lin4 "$OUT/lin4s_view"
    ( cd "$OUT/lin4s_view" && export ASP_BUILD_DIR="$OUT/build_lin4s" \
      && for u in dec fork lane coll; do
           asp export rtl l4_t$u --wrap tapa --task lin4_$u --set NP="$NP" --inline \
             --out "$OUT/l4${u}_rtl" || exit 1
           [[ -z ${SPLIT_CM:-} ]] || asp export cmodel l4_t$u --wrap tapa --task lin4_$u \
             --set NP="$NP" --cxx "$CXX" --out "$OUT/l4${u}_cm" || exit 1
         done ) > "$OUT/export_l4split.log" 2>&1 || { tail -5 "$OUT/export_l4split.log"; exit 1; }
    echo "$KEY_S" > "$OUT/l4split_base.txt"
  fi
  echo "split engine in $OUT: $(cat "$OUT/l4split_base.txt")"
fi
echo "exports in $OUT: $(cat "$OUT/attn_base.txt"); $(cat "$OUT/l4eng_base.txt")"
