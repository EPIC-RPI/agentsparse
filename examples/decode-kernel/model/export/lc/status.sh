#!/usr/bin/env bash
# Progress of the confirmation run: cells done per (task, length), live workers.
cd "${LC_DIR:?LC_DIR: the run directory on the GPU host (items/, out/, code/, data/)}" || exit 1
for f in items/*.jsonl; do b=$(basename $f .jsonl); n=$(wc -l < $f); c=$(( (n + 9) / 10 )); d=$(ls out/k/res/${b}_*.jsonl 2>/dev/null | wc -l); echo "$b cells $d/$c"; done
