#!/usr/bin/env bash
# run.sh [RUNS] [OUT]: the differential g++ test of the small-buffer split (adopted from the
# a review, 2026-11-28): the old monolithic core sb_mux_task (hw/hls/sb_mux.h
# at bd73f10, taken from git, namespace renamed) against the arbiter and server of the working
# tree, on RUNS seeded random request sets of both masters (every client's words waiting); every
# client's answers, the memory channels, the beats consumed and the words each client leaves
# unread must agree. Function only, not timing. Prints "N of RUNS runs differ"; exit 0 when none.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); STUDY=$(cd "$HERE/../.." && pwd)
RUNS=${1:-1500}; OUT=${2:-${ASP_BUILD_DIR:-/tmp}/sbdiff}
mkdir -p "$OUT/old" "$OUT/new"
git -C "$STUDY" show bd73f10:hw/hls/sb_mux.h > "$OUT/old/sb_mux.h"
git -C "$STUDY" show bd73f10:hw/hls/mem_words.h > "$OUT/old/mem_words.h"
cp "$STUDY/hw/hls/sb_mux.h" "$STUDY/hw/hls/mem_words.h" "$OUT/new/"
PY=$(head -n1 "$(command -v asp)" | cut -c3-)
COMPAT=$("$PY" -c "import agentsparse, pathlib; print(pathlib.Path(agentsparse.__file__).parent / 'flow/data/hls')")
for tu in old new; do  # one translation unit per core: both define dkm names
  g++ -std=c++17 -O1 -c "$HERE/${tu}_tu.cpp" -I"$OUT" -I"$OUT/$tu" -I"$HERE" -I"$STUDY/hw/hls/gen" -I"$COMPAT" -o "$OUT/$tu.o"
done
g++ -std=c++17 -O1 "$HERE/main.cpp" "$OUT/old.o" "$OUT/new.o" -I"$HERE" -I"$STUDY/hw/hls/gen" -I"$COMPAT" -o "$OUT/difft"
"$OUT/difft" "$RUNS"
