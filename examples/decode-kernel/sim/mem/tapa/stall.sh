#!/usr/bin/env bash
# stall.sh TASK HDL_DIR CASE_DIR OUT [asp harness stall options...]
# The back-pressure check (asp harness stall) of one memory task's TAPA-generated RTL
# (HDL_DIR: a tapa compile's work/hdl) on one golden case (model/gen_vectors.py): every
# stream of the task, its memory channels included (the async_mmap channels are FIFO ports
# of the task's module), from the case's .hex files; a channel the task does not use gets
# an empty file (no words in, none expected out). The scalars: base offsets 0, kv_bytes
# from the case. attn_rmux's END counters (rdone) start with a cycle count no golden
# predicts: rdone is given its golden words, and the run's one expected mismatch is S34
# word 1 (the cycle counter; word 0 is the early status-9 token when the case refuses).
# TAPA gives attn_rmux peek ports (istream mrsp_peek_k, and mreq_peek_k as scalars) it never
# uses: they are tied empty / 0. The split small-buffer masters: sb_arb_rd / sb_arb_rw (the
# arbiters: client streams and the link xreq / xrsp), sb_rd / sb_rw (the servers: the link and
# the memory), sb_pair_rd / sb_pair_rw (both joined by the link FIFOs, tapa/sb_pair.v.in, with
# the old master's ports: the same files drive mux_rd / mux_rw, the old monolithic sb_rd /
# sb_rw of bd73f10, for the cycle comparison). Their peek ports are tied empty / 0. Where
# several clients are active the arbiter's grant order depends on when requests arrive, so
# under stall > 0 a case's order must be forced by gates (the study's design log, the split).
set -euo pipefail
TASK=$1; HDL=$2; C=$3; OUT=$4; shift 4
TOP=$TASK; EXTRA=""
E=$OUT/empty.hex; mkdir -p "$OUT"; : > "$E"
meta() { python3 -c "import json,sys; print(json.load(open('$C/meta.json')).get('$1', 0))"; }
s() { echo "--stream $1=$C/$2.hex"; }
z() { echo "--stream $1=$E"; }
mem() {  # one async_mmap named $1: reads from $2/$3 (or none), writes from $4/$5/$6 (or none)
  local m=$1
  [ "$2" = - ] && echo "$(z ${m}_read_addr) $(z ${m}_read_data)" || echo "$(s ${m}_read_addr $2) $(s ${m}_read_data $3)"
  [ "$4" = - ] && echo "$(z ${m}_write_addr) $(z ${m}_write_data) $(z ${m}_write_resp)" \
               || echo "$(s ${m}_write_addr $4) $(s ${m}_write_data $5) $(s ${m}_write_resp $6)"
  echo "--scalar ${m}_read_addr_offset=0 --scalar ${m}_write_addr_offset=0"
}
case $TASK in
  w_rd)   ARGS="$(s cmd cmd) $(s wb wb) $(mem mem ra rd -)" ;;
  t_rd)   ARGS="$(s cmd cmd) $(s done done) $(s tab tab) $(mem mem ra rd -)" ;;
  g_rd)   ARGS="$(s cmd cmd) $(s done done) $(s gain out) $(mem mem ra rd -)" ;;
  r_rd)   ARGS="$(s cmd cmd) $(s done done) $(s rope out) $(mem mem ra rd -)" ;;
  e_rd)   ARGS="$(s cmd cmd) $(s done done) $(s row row) $(s tokin tokin) $(mem emb ra rd -) $(mem tok ta td -)" ;;
  kv_app) ARGS="$(s cmd cmd) $(s done done) $(s tok tok) $(s ack ack) $(s aw aw) $(s w w) $(s b b) --scalar kv_bytes=$(meta kv_bytes)" ;;
  kv_mem) ARGS="$(s mreq mreq) $(s mrsp mrsp) $(s aw aw) $(s w w) $(s b b) $(s mdone mdone) $(mem mem ra rd wa wd wr) --scalar kv_bytes=$(meta kv_bytes)" ;;
  attn_rmux) ARGS="$(s areq areq) $(s arsp arsp) $(s mreq_0 mreq0) $(s mreq_1 mreq1) $(s mrsp_0 mrsp0) $(s mrsp_1 mrsp1) $(s rdone rdone) $(z mrsp_peek_0) $(z mrsp_peek_1) --scalar mreq_peek_0=0 --scalar mreq_peek_1=0 --scalar eng=$(meta eng) --scalar kv_bytes=$(meta kv_bytes)" ;;
  mux_rd) TOP=sb_rd; ARGS="$(s req_0 req0) $(s req_1 req1) $(s req_2 req2) $(s rsp_0 rsp0) $(s rsp_1 rsp1) $(s rsp_2 rsp2) $(z req_peek_0) $(z req_peek_1) $(z req_peek_2) --scalar rsp_peek_0=0 --scalar rsp_peek_1=0 --scalar rsp_peek_2=0 $(mem sba ra rd -)" ;;
  mux_rw) TOP=sb_rw; ARGS="$(s req_0 req0) $(s req_1 req1) $(s req_2 req2) $(s rsp_0 rsp0) $(s rsp_1 rsp1) $(s rsp_2 rsp2) $(z req_peek_0) $(z req_peek_1) $(z req_peek_2) --scalar rsp_peek_0=0 --scalar rsp_peek_1=0 --scalar rsp_peek_2=0 $(mem sbb ra rd wa wd wr)" ;;
  sb_arb_rd|sb_arb_rw)
          XQ=$([ $TASK = sb_arb_rd ] && echo xqa || echo xqb)
          ARGS="$(s req_0 req0) $(s req_1 req1) $(s req_2 req2) $(s rsp_0 rsp0) $(s rsp_1 rsp1) $(s rsp_2 rsp2) $(s xreq $XQ) $(s xrsp xrsp) $(z req_peek_0) $(z req_peek_1) $(z req_peek_2) --scalar rsp_peek_0=0 --scalar rsp_peek_1=0 --scalar rsp_peek_2=0" ;;
  sb_rd)  ARGS="$(s xreq xqa) $(s xrsp xrsp) $(mem sba ra rd -)" ;;
  sb_rw)  ARGS="$(s xreq xqb) $(s xrsp xrsp) $(mem sbb ra rd wa wd wr)" ;;
  sb_pair_rd|sb_pair_rw)
          M=${TASK#sb_pair_}; B=$([ $M = rd ] && echo sba || echo sbb); QW=$([ $M = rd ] && echo 53 || echo 258)
          sed "s/@M@/$M/g; s/@B@/$B/g; s/@QW@/$QW/g" "$(dirname "$0")/sb_pair.v.in" > "$OUT/$TASK.v"
          EXTRA="$OUT/$TASK.v"
          if [ $M = rd ]; then MEM="$(mem sba ra rd -)"; else MEM="$(mem sbb ra rd wa wd wr)"; fi
          ARGS="$(s req_0 req0) $(s req_1 req1) $(s req_2 req2) $(s rsp_0 rsp0) $(s rsp_1 rsp1) $(s rsp_2 rsp2) $MEM" ;;
  p_wr)   ARGS="$(s cmd cmd) $(s done done) $(s pr_h pr_h) $(s pr_tap pr_tap) $(s pr_q pr_q) $(s pr_tok pr_tok) $(s pr_tokin pr_tokin) $(mem dump - - wa wd wr) --scalar probe=$(meta probe)" ;;
  *) echo "unknown task $TASK"; exit 2 ;;
esac
# shellcheck disable=SC2086
exec asp harness stall "$HDL" $EXTRA --top "$TOP" $ARGS --out "$OUT" "$@"
