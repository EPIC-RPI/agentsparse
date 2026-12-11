#!/usr/bin/env bash
# tapa compile of d_qkv alone (tapa/qkv_top.cpp, the task in a one-task graph), at the
# point's rendered parameters (hw/hls/gen/params.h), as the kernel's graph compiles it
# (dk-seq hw/tapa/compile.sh: Vitis HLS under one host slot, config_rtl -reset all).
#   tapa/compile.sh OUT        OUT/work: tapa's work directory; OUT/compile.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDY="$(dirname "$HERE")"
OUT=$1; J=${JOBS:-4}
# PATH: the framework's hardware environment and TAPA (tapa, tapa g++) first
export ASP_SLOT_POLICY=${ASP_SLOT_POLICY:-wait}
mkdir -p "$OUT"; cd "$OUT" || exit 1
rm -rf work
asp slots run --kind hls --procs "$J" --name "dk-qkv-tapa" -- tapa -w work compile \
  --top QkvTop --part-num xcu280-fsvh2892-2L-e --clock-period 3.33 -j "$J" \
  --keep-hls-work-dir -f "$HERE/qkv_top.cpp" -c "-I$HERE" -c "-I$STUDY/hw/hls" \
  -c "-I$STUDY/hw/hls/gen" --other-hls-configs "config_rtl -reset all" \
  -o work/qkv.xo > compile.log 2>&1
rc=$?
echo "tapa compile d_qkv: exit $rc"
grep -E '^E[0-9]|ERROR|error:' compile.log | cut -c1-300 | head -20
[[ $rc == 0 ]] || exit $rc
# every module instantiated in work/hdl is defined there (dk-seq a framework limitation noted by the study)
python "$HERE/check_hdl.py" work/hdl || exit $?
# the framework's scan for the two co-simulation-only hang classes (a pipelined task loop
# holding a word, a read scheduled with or before a write); the one-task graph's
# forwarders' waivers in tapa/hls_waivers.toml
asp lint --hls-build work --waivers "$HERE/hls_waivers.toml" | tail -2
exit ${PIPESTATUS[0]}
