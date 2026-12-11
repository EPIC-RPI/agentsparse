#!/usr/bin/env bash
# The counter bitstream (link_1b_clk: l1b-clk, the cycle counter and per-phase / per-unit clock words; 275 MHz) on the card: the first bitstream's job files
# with the xclbin path changed, compared by card/l1b_read.py against the same references, probe-off and
# 1-step timing runs, records by card/l1b_import.py. Stops at the first mismatch: buffers kept, one repeat; if
# it repeats, the first bitstream runs the same call (a timing-marginal bitstream is the hypothesis; no patch).
# Card sessions are single `asp xclbin run` calls (the runner takes the card lock itself).
X=<data>/card-sessions; cd $X
M=$X/mark/clk; mkdir -p $M; rm -f $M/*
L=$X/log/clk.log; : > $L
SET=<data>/dk-export/card_l1b_hadq_m2; IM=$SET/images; RUNS=$SET/runs
XB1=<data>/dk-seq/link_1b/dk_top.xclbin
XB=<data>/dk-seq/link_1b_clk/dk_top.xclbin
S=<studies>/dk-seq; C=$X/card_clk; mkdir -p $C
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
card() {  # card NAME SRCDIR [REF]: run, compare, one repeat on a difference, then the first bitstream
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
    if ! grep -q "^L1B PASS" $C/$name/read2.log; then
      mv $C/$name/buf $C/$name/buf_repeat
      mkdir -p $C/${name}_xb2; sed "s#^xclbin = .*#xclbin = \"<data>/dk-seq/link_1b_r3/dk_top.xclbin\"#" $src/job.toml > $C/${name}_xb2/job.toml; cp $src/call.json $C/${name}_xb2/   # r3, same call
      run1 $C/${name}_xb2
      ( cd $S && $T $PYH card/l1b_read.py $C/${name}_xb2 $RUNS/$ref/emu ) > $C/${name}_xb2/read.log 2>&1
      echo "r3, same call: $(tail -1 $C/${name}_xb2/read.log)" >> $L
    fi
    echo "STOP: $name differs on the counter bitstream" >> $L; fin 1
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
D=$X/card_dry; D2=$X/card2

step "0: the bitstream"
sha256sum $XB >> $L
$ASP xclbin info $XB > $C/info.txt 2>&1; grep -iE 'clock|MHz|kernel|loads' $C/info.txt | head -12 >> $L
flock <workspace>/.card.lock $ASP xclbin check $XB >> $L 2>&1; echo "check rc $?" >> $L
( cd $S && $PYH card/l1b_check_job.py $D/dense16/job.toml <data>/dk-seq/link_1b_clk/kernel_fp.xo \
    <data>/dk-seq/link_1b_clk/link.ini $IM/MANIFEST.json | tail -2 ) >> $L 2>&1

step "1: refused, dense16, sparse2k (8 steps, probe 2)"
if [[ ! -d $C/refused/buf ]]; then
job refused $D/refused; run1 $C/refused
echo "refused: $(grep RAN $C/refused/run.log) $(stat $C/refused)" >> $L
( cd $S && $PYH card/l1b_import.py $C/refused --expect-status 1 2>&1 | tail -1 ) >> $L
fi
card dense16 $D/dense16
card sparse2k $D/sparse2k

step "2: the long-context table (probe 2, compared), then probe-off and 1-step"
for c in dense2k dense4k dense16k sparse4k sparse16k sparse4k_B140 sparse16k_B140; do card $c $D/$c; done
for c in dense16 sparse2k dense2k dense4k dense16k sparse4k sparse16k sparse4k_B140 sparse16k_B140; do
  timing $c $D/${c}_p0 $D/${c}_n1
done

step "3: long generation (sparse16k 256 steps probe 2)"
card sparse16k_256 $D2/sparse16k_256
step "4: 64k (sparse B70, B140; dense 7-step prefix), compared; then probe-off and 1-step"
G=$X/card_64k
card sparse64k $G/sparse64k
card sparse64k_B140 $G/sparse64k_B140
mkdir -p $X/card_64k_clk
( cd $X/card_64k_clk && $T $PYH $S/card/l1b_call.py $IM dense64k $X/card_64k_clk/dense64k_s7 --steps 7 --xclbin $XB ) >> $L 2>&1 || { echo "STOP: l1b_call dense64k --steps 7" >> $L; fin 1; }
sed -i "s#^workload = .*#workload = \"card_l1b_hadq_m2/dense64k_s7\"#" $X/card_64k_clk/dense64k_s7/job.toml
card dense64k_s7 $X/card_64k_clk/dense64k_s7 dense64k
R2=$X/card_r2
for t in sparse64k_p0 sparse64k_n1 sparse64k_B140_p0 sparse64k_B140_n1 dense64k_s7 dense64k_n1; do
  n=${t/dense64k_s7/dense64k_s7p0}; job $n $R2/$t; run1 $C/$n
  echo "$t: $(grep RAN $C/$n/run.log) $(stat $C/$n)" >> $L
done
echo "== xbutil: the clocks (read only)" >> $L
flock <workspace>/.card.lock xbutil examine -d 0000:41:00.1 -r dynamic-regions > $C/xbutil_dyn.txt 2>&1; grep -i -E "clock|mhz|freq" $C/xbutil_dyn.txt | head -12 >> $L
echo "PART DONE $(date +%T)" >> $L
fin 0
