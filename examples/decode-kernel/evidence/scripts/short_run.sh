#!/usr/bin/env bash
# The short-context calls (dense and sparse at 200, 512 and 1,024 tokens of context; two generations of
# 1,024 steps from 164 and 615 prompt tokens) on the N2 bitstream (fe78d8d2, the card's): the first bitstream's job files
# with the xclbin path changed, compared by card/l1b_read.py against the same references, probe-off and
# 1-step timing runs, records by card/l1b_import.py. Stops at the first mismatch: buffers kept, one repeat; if
# it repeats, the first bitstream runs the same call (a timing-marginal bitstream is the hypothesis; no patch).
# Card sessions are single `asp xclbin run` calls (the runner takes the card lock itself).
X=<data>/card-sessions; cd $X
M=$X/mark/short; mkdir -p $M; rm -f $M/*
L=$X/log/short.log; : > $L
SET=<data>/dk-export/card_l1b_hadq_m2; IM=$SET/images; RUNS=$SET/runs
XB1=<data>/dk-seq/link_1b/dk_top.xclbin
XB=<data>/dk-seq/link_1b_n2/dk_top.xclbin
S=<studies>/dk-seq; C=$X/card_short; mkdir -p $C
PYH=<envs>/asparse-hw/bin/python; ASP=<envs>/asparse-hw/bin/asp
export ASP_BUILD_DIR=$X/build ASP_SLOT_POLICY=wait
T="nice -n 19 taskset -c 0-7"
step() { echo "== $1: $(date +%T)" >> $L; }
fin() { echo "$1" > $M/RC; touch $M/DONE; exit "$1"; }
job() {  # job NAME SRCDIR: the source job with this bitstream's path (its own outdir buf/ here)
  mkdir -p $C/$1; sed "s#^xclbin = .*#xclbin = \"$XB\"#" $2/job.toml > $C/$1/job.toml
  for f in call.json call.txt; do [[ -f $2/$f ]] && cp $2/$f $C/$1/; done
  grep -q "^xclbin = \"$XB\"" $C/$1/job.toml || { echo "STOP: job $1" >> $L; fin 1; }
}
run1() { ( cd $C && $T $ASP xclbin run $1/job.toml > $1/run.log 2>&1 ); }
stat() { $PYH -c "
import struct; w=struct.unpack('<12Q', open('$1/buf/sbb.bin','rb').read()[16777216:16777216+96]); print('status', hex(w[1]), 'steps', w[2], 'trips', w[4], 'phases', w[5:11])"; }
card() {  # card NAME SRCDIR [REF]: run, compare, one repeat on a difference (same bitstream, nothing reloaded)
  local name=$1 src=$2 ref=${3:-$1}
  job $name $src
  run1 $C/$name || { echo "STOP: card run $name"; tail -5 $C/$name/run.log; } >> $L
  grep -q RAN $C/$name/run.log || fin 1
  echo "$name card: $(grep RAN $C/$name/run.log)" >> $L
  ( cd $S && $T $PYH card/l1b_read.py $C/$name $RUNS/$ref/emu ) > $C/$name/read.log 2>&1
  tail -1 $C/$name/read.log >> $L
  if ! grep -q "^L1B PASS" $C/$name/read.log; then
    grep -v ": equal" $C/$name/read.log | head -8 >> $L
    mv $C/$name/buf $C/$name/buf_first; run1 $C/$name
    ( cd $S && $T $PYH card/l1b_read.py $C/$name $RUNS/$ref/emu ) > $C/$name/read2.log 2>&1
    echo "repeat: $(tail -1 $C/$name/read2.log)" >> $L
    echo "STOP: $name differs on the N2 bitstream (outputs kept; nothing reloaded)" >> $L; fin 1
  fi
  ( cd $S && $PYH card/l1b_import.py $C/$name $RUNS/$ref/emu | tail -1 ) >> $L 2>&1
}
timing() {  # timing NAME SRC_P0 SRC_N1: probe-off 8 steps and 1 step (the first bitstream's timing jobs)
  for v in p0 n1; do
    local src=$2; [[ $v == n1 ]] && src=$3
    job $1_$v $src; run1 $C/$1_$v
    echo "$1 $v: $(grep RAN $C/$1_$v/run.log) $(stat $C/$1_$v)" >> $L
  done
}

E=$X/dk-export-lc2; PYA=<envs>/agentsparse/bin/python
refs() { ( cd $E && $T $PYA model/card_l1b.py lc2 --out $SET "$@" ) >> $X/log/short_refs.log 2>&1 || { echo "STOP: references $*" >> $L; tail -5 $X/log/short_refs.log >> $L; fin 1; }
         grep -h "prompt tokens" $X/log/short_refs.log | tail -n $# >> $L; }
mk() {  # mk NAME: the call's job from the images, for this bitstream
  mkdir -p $X/card_shortsrc
  ( cd $X/card_shortsrc && $T $PYH $S/card/l1b_call.py $IM $1 $X/card_shortsrc/$1 --xclbin $XB ) >> $L 2>&1 || { echo "STOP: l1b_call $1" >> $L; fin 1; }
  sed -i "s#^workload = .*#workload = \"card_l1b_hadq_m2/$1\"#" $X/card_shortsrc/$1/job.toml
}
tim() {  # tim NAME: probe-off 8 steps and 1 step from the call's job
  local src=$X/card_shortsrc/$1
  for v in p0 n1; do d=$C/$1_$v; mkdir -p $d; cp $src/call.json $d/
    if [[ $v == p0 ]]; then sed -e 's/^probe = 2$/probe = 0/' -e 's/^probe_w = 2$/probe_w = 0/' -e "s#^xclbin = .*#xclbin = \"$XB\"#" -e 's#^workload = "\(.*\)"#workload = "\1_probe0"#' $src/job.toml > $d/job.toml
    else sed -e 's/^n_steps = 8$/n_steps = 1/' -e 's/^attn_frames = 512$/attn_frames = 64/' -e 's/^attn_frames_u = 512$/attn_frames_u = 64/' -e 's/^probe = 2$/probe = 0/' -e 's/^probe_w = 2$/probe_w = 0/' -e "s#^xclbin = .*#xclbin = \"$XB\"#" -e 's#^workload = "\(.*\)"#workload = "\1_1step_probe0"#' $src/job.toml > $d/job.toml; fi
    run1 $d; echo "$1 $v: $(grep RAN $d/run.log) $(stat $d)" >> $L
  done
}
step "c/d: references (dense and B70 sparse at 200, 512, 1,024; 8 steps, probe 2)"
refs dense200 dense512 dense1024 sparse200 sparse512 sparse1024
step "c/d: card, compared, then probe-off and 1-step"
for c in dense200 dense512 dense1024 sparse200 sparse512 sparse1024; do mk $c; card $c $X/card_shortsrc/$c; done
for c in dense200 dense512 dense1024 sparse200 sparse512 sparse1024; do tim $c; done
touch $M/CD_DONE
step "a/b: references (dense, 1,024 steps from 164 and from 615 prompt tokens, probe 0)"
refs dense164_1024 dense615_1024
step "a/b: card, compared"
for c in dense164_1024 dense615_1024; do mk $c; card $c $X/card_shortsrc/$c; done
echo "PART DONE $(date +%T)" >> $L
fin 0
