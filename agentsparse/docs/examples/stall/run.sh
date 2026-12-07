#!/usr/bin/env bash
# The stall check (asp harness stall) on two small canned tasks, no vendor tool, a few
# seconds: cn_pair deadlocks (its internal FIFO fa is two deep, shorter than the group of 4
# words its feeder writes before it writes fb), cn_pair_deep (fa four deep) passes under
# random stalls.
# Both tasks are in tests/data/stall/canned/cn_pair.v; the stream files here are 16
# random 16-bit words a and b and the expected outputs 3a + b.
#
#   docs/examples/stall/run.sh [OUT]      (OUT defaults to /tmp/asp-stall-example)
set -u
here=$(cd "$(dirname "$0")" && pwd)
rtl="$here/../../../tests/data/stall/canned"
out=${1:-/tmp/asp-stall-example}
streams=(--stream "a=$here/a.hex" --stream "b=$here/b.hex" --stream "out_r=$here/out.hex"
         --scalar groups=4)
echo "\$ asp harness stall tests/data/stall/canned --top cn_pair ... --stall 0.3 --seed 1 --watchdog 300"
asp harness stall "$rtl" --top cn_pair "${streams[@]}" --stall 0.3 --seed 1 --watchdog 300 \
    --out "$out/pair"
echo "(exit $?: 1 is a failed check)"
echo
echo "\$ asp harness stall tests/data/stall/canned --top cn_pair_deep ... --stall 0.3 --seed 1 --seed 2"
asp harness stall "$rtl" --top cn_pair_deep "${streams[@]}" --stall 0.3 --seed 1 --seed 2 \
    --out "$out/deep"
echo "(exit $?)"
