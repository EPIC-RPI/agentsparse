#!/usr/bin/env bash
# tapa compile of the kernel program (hw/tapa/dk_kernel.cpp, the file the software
# simulation runs) at a configuration, then asp export pack with the two RTL units' exports
# in place of their placeholders. Vitis HLS of every task under one host slot (hls kind);
# TAPA reads no directives file, so config_rtl -reset all goes in as --other-hls-configs
# (the element tasks rely on it: a register TAPA's default leaves unreset starts at its
# initial value on the card and at random in a random-start RTL simulation).
#
#   link/compile.sh CONFIG OUT [UNITS]     CONFIG: toyD | toyD1 | toyDs | toyDm | l1b   (NO_PACK=1: compile only)
#     toyDm: toy-D in l1b's structure (the 32-master map, the split linear engine at NP = 3)
#     OUT/work          tapa's work directory (hdl/, report/, report.json, kernel.xo with
#                       the placeholders still in it)
#     OUT/pack/kernel.xo  the packed kernel with attn_k's and l4_eng's RTL
#     UNITS             the exports (sim/export_units.sh; default ASP_BUILD_DIR/units, else the
#                       study's build directory's)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDY="$(dirname "$HERE")"
SIM="$STUDY/sim"
C=$1; OUT=$2
# the configuration's weight ports P (lin4's lane groups), from the kernel's configuration
KC=${C/toy/toy-}; [[ $C == toyDs || $C == toyD1 || $C == toyDm ]] && KC=toy-D; [[ $C == l1bh4 ]] && KC=l1b
source "$HERE/paths.sh"
NP=$(PYTHONPATH="$STUDY/model" "$DK_PY" -c "import dk_config; print(dk_config.get('$KC').P)") || exit 1
UD=${ASP_BUILD_DIR:-$DK_WORK}/units; [[ $NP == 3 ]] || UD=${UD}_np$NP
U="${3:-$UD}"
J=${JOBS:-8}
# QKV_HLS: another directory for dk-qkv's core (a scratch copy with a change under
# trial; every result from it is labelled so). Default: the vendored pin.
Q="${QKV_HLS:-$STUDY/hw/qkv/hls}"
export ASP_SLOT_POLICY=${ASP_SLOT_POLICY:-wait}
# lin4: the joined engine at the toys, its four called tasks at l1b and toyDs
L4="l4eng"; [[ $C == l1b || $C == l1bh4 || $C == toyDs || $C == toyDm ]] && { L4="l4dec l4fork l4lane l4coll"; export SPLIT=1; }
"$SIM/export_units.sh" "$U" "$NP" || exit 1
EXPORTS="--export $U/attn_rtl"; INC="-c -I$U/attn_rtl/tapa"
for x in $L4; do EXPORTS="$EXPORTS --export $U/${x}_rtl"; INC="$INC -c -I$U/${x}_rtl/tapa"; done
python "$STUDY/hw/tapa/gen_dk_top.py" kernel "${C/toy/toy-}" || exit 1
[[ -n ${NO_PACK:-} ]] && PACK=0 || PACK=1
mkdir -p "$OUT"; cd "$OUT" || exit 1
rm -rf work pack; date -Is > compile_started.txt
asp slots run --kind hls --procs "$J" --name "dk-top-compile-$C" -- tapa -w work compile \
  --top dk_top --part-num xcu280-fsvh2892-2L-e --clock-period 3.33 -j "$J" --keep-hls-work-dir \
  -f "$STUDY/hw/tapa/dk_kernel.cpp" -c "-I$STUDY/hw/tapa/gen/kernel_$C" \
  -c "-I$STUDY/hw/mem/hls" -c "-I$STUDY/hw/mem/tapa" \
  -c "-I$STUDY/hw/elem/hls" -c "-I$STUDY/hw/elem/hls/gen" \
  -c "-I$Q" -c "-I$STUDY/hw/qkv/hls/gen" \
  -c "-I$STUDY/hw/seq" -c "-I$STUDY/hw/seq/gen" -c "-I$STUDY/hw/glue" \
  $INC \
  --other-hls-configs "config_rtl -reset all" -o work/kernel.xo > compile.log 2>&1
rc=$?; date -Is > compile_finished.txt
echo "tapa compile $C: exit $rc"
grep -E '^E[0-9]|ERROR|error:' compile.log | cut -c1-300 | head -20
[[ $rc == 0 ]] || exit $rc
python "$HERE/report.py" work
# MMAP_BUF / MMAP_AW: the memory adapters' BufferSize and AddrWidth, which tapa compile does not
# expose (link/mmap_params.py; a project note). Default 26 and 34 (adopted).
MMAP_BUF=${MMAP_BUF-26}; MMAP_AW=${MMAP_AW-34}   # adopted 2026-11-28 (the study's design log); set empty for TAPA's
if [[ -n ${MMAP_BUF:-}${MMAP_AW:-} ]]; then
  python "$HERE/mmap_params.py" work ${MMAP_BUF:+--buffer $MMAP_BUF} ${MMAP_AW:+--addr $MMAP_AW} || exit 1
fi
# the graph's register slices (hw/tapa/gen_dk_top.py RELAY): named channels as relays in
# what is checked and packed only. work/hdl/dk_top.v is put back as tapa compile (and mmap_params)
# left it when this script ends: asp floorplan apply reads TAPA's top (every channel a `fifo`)
# and makes its own relays, and link_1b.sh runs relay_params.py again on the applied top.
cp work/hdl/dk_top.v work/dk_top.v.norelay || exit 1
trap 'mv -f work/dk_top.v.norelay work/hdl/dk_top.v' EXIT
python "$HERE/relay_params.py" work || exit 1
# every module instantiated in work/hdl is defined there (a framework limitation noted by the study: Vitis drops a memory
# with an over-long name silently): the framework's check, before any pack
asp export pack work $EXPORTS --check-only > check.log 2>&1 \
  || { fold -w 200 check.log | tail -4; echo "the generated RTL is incomplete: no pack"; exit 1; }
[[ $PACK == 1 ]] || exit 0
mkdir pack
asp export pack work $EXPORTS --out "$OUT/pack/kernel.xo" \
  > pack.log 2>&1
rc=$?; echo "asp export pack: exit $rc"; fold -w 200 pack.log | tail -4
exit $rc
