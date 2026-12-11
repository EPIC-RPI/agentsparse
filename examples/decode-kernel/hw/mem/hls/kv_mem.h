// kv_mem: the memory task of one K/V pseudo-channel (kernel contract 1.2, S19-S21, S25,
// S26, S35; C8, C10). It owns the port's only master: bursting reads for the attention
// engine's requests (through attn_rmux) and the appender's whole-beat writes. Invoked once
// per kernel call; ends after the end-of-call request word and the appender's end word.
// The per-port read bound is attn_rmux's (C10 as revised in K1), as is the refusal of a
// request kv_mem could not serve (kv_req_shape, a review); the write bound is kv_mem's,
// always (a review). KV_BOUND = 1 builds
// the same check here instead (this study's measurement of what it costs).
#ifndef KV_MEM_H
#define KV_MEM_H
#include "mem_words.h"

namespace dkm {  // this study's names (see mem_words.h)

typedef HLS_UINT(72) mreq_t;   // S25: [63:0] addr (bytes, port tag stripped), [68:64]
                               // beats, [70:69] tag, [71] eoc
typedef HLS_UINT(259) mrsp_t;  // S26: [255:0] data, [257:256] tag, [258] last
typedef HLS_UINT(64) kvaw_t;   // S19: [31:0] addr, [39:32] beats - 1, [40] end
typedef HLS_UINT(289) kvw_t;   // S20: [255:0] data, [287:256] strobes, [288] last
typedef HLS_UINT(8) kvb_t;     // S21: [1:0] BRESP
typedef uint8_t wresp_t;       // async_mmap write response: beats - 1 of one AXI burst

#define BRESP_OKAY 0
#define BRESP_SLVERR 2

// Stage:      kv_req_shape
// Function:   Whether a read request has a shape a K/V port serves: beats in
//             [1, KV_MAX_BEATS], the address beat aligned, the bytes inside one 4 KiB
//             page. attn_rmux refuses on it (with its early token, a review); kv_mem
//             applies it again as a backstop no routed request reaches.
// Golden:     model/dk_mem.py::kv_req_shape
// Latency:    combinational
// Interfaces: request [level]: addr, beats;
//             accepted [level]: return
// Parameters: KV_MAX_BEATS, TB_DEFECT
static inline bool kv_req_shape(HLS_UINT(64) addr, HLS_UINT(5) beats) {
  // inside one 4 KiB page: the offset in the page plus the bytes reach at most 4096 (a
  // 13-bit sum, not a 64-bit one)
  const HLS_UINT(13) in_page = (HLS_UINT(13))addr(11, 0) + (HLS_UINT(13))beats * BEAT_BYTES;
  const bool four_k = in_page <= KB4 || TB_DEFECT == 2;
  return beats >= 1 && beats <= KV_MAX_BEATS && addr(4, 0) == 0 && four_k;
}

// Stage:      kv_req_ok
// Function:   Whether kv_mem serves a read request (else refused: answered with its count
//             of zero-valued beats, one for a count of 0, nothing read): its shape
//             (kv_req_shape) and, with KV_BOUND, the bytes inside the port's buffer.
// Golden:     model/dk_mem.py::kv_req_ok
// Latency:    combinational
// Interfaces: request [level]: addr, beats;
//             bound [static]: kv_bytes;
//             accepted [level]: return
// Parameters: KV_BOUND
static inline bool kv_req_ok(HLS_UINT(64) addr, HLS_UINT(5) beats, HLS_UINT(64) kv_bytes) {
  return kv_req_shape(addr, beats) &&
         (KV_BOUND == 0 || addr + (HLS_UINT(64))beats * BEAT_BYTES <= kv_bytes);
}

// Stage:      kv_wr_ok
// Function:   Whether a write burst of the appender is written (else refused: its beats
//             are read and dropped, answered SLVERR, kv_app's status 5): the address beat
//             aligned, the bytes inside one 4 KiB page and inside the port's buffer
//             (kv_bytes), always: the appends are the one writer whose mistakes persist and
//             tail_base is host data (a review).
// Golden:     model/dk_mem.py::kv_wr_ok
// Latency:    combinational
// Interfaces: burst [level]: addr, beats;
//             bound [static]: kv_bytes;
//             accepted [level]: return
// Parameters: none
static inline bool kv_wr_ok(HLS_UINT(32) addr, HLS_UINT(9) beats, HLS_UINT(64) kv_bytes) {
  const HLS_UINT(15) in_page = (HLS_UINT(15))addr(11, 0) + (HLS_UINT(15))beats * BEAT_BYTES;
  return addr(4, 0) == 0 && in_page <= KB4 &&
         (HLS_UINT(64))addr + (HLS_UINT(64))beats * BEAT_BYTES <= kv_bytes;
}

// The read side's state: a request being issued (act), one accepted behind it (nxt), the
// order queue's pointers and counters; push / pop: this cycle's queue changes (the count
// is updated once, at the end of the cycle).
struct kv_rd_s {
  bool end, act, nxt, push, pop;
  skid2_s<mrsp_t> o;  // the responses' two-entry buffer
  HLS_UINT(27) a_addr;  // the issuing request's next beat index
  mreq_t n_raw;         // the held request word, checked a cycle after it is taken
  HLS_UINT(5) a_n, a_i, n_n;
  HLS_UINT(6) cnt, head, tail, k;
  HLS_UINT(64) beats, reqs, refused;
};

// Stage:      kv_rd_issue
// Function:   Write one beat index of the issuing request (act) to the read-address
//             channel; check the held request word (nxt, taken in an earlier cycle) and
//             queue it, refused (no read) or as the next to issue when act is free or sent
//             its last index this cycle; take the next request word, raw, into nxt when it
//             was free at the start of the cycle (eoc ends the read side). A request of one
//             beat takes two cycles; one of 16 beats keeps one index a cycle.
// Golden:     model/dk_mem.py::kv_mem_job
// Latency:    combinational (one trip of kv_mem_loop)
// Interfaces: requests [stream]: mreq;
//             read address [stream]: ra;
//             order queue [memory]: q_n, q_tag, q_zero;
//             bound [static]: kv_bytes;
//             state [level]: s
// Parameters: KV_RQ
template <class MREQ, class RA>
static inline void kv_rd_issue(MREQ &mreq, RA &ra, HLS_UINT(64) kv_bytes, kv_rd_s &s,
                               HLS_UINT(5) q_n[KV_RQ], HLS_UINT(2) q_tag[KV_RQ],
                               bool q_zero[KV_RQ]) {
  // every decision on the state at the start of the cycle (act, nxt, cnt), so no FIFO
  // access waits on another's result in the same cycle; a request word is taken raw in one
  // cycle and checked from that register in a later one
  const bool act0 = s.act, nxt0 = s.nxt;
  bool last_out = false;
  if (act0 && NB_WRITE(ra, (uint64_t)s.a_addr)) {
    s.a_addr++;
    s.a_i++;
    last_out = s.a_i == s.a_n;
  }
  if (last_out) s.act = false;
  if (nxt0 && s.cnt < KV_RQ - 1) {  // check the held request, queue it, maybe issue it
    const HLS_UINT(5) nb = s.n_raw(68, 64);
    const bool ok = kv_req_ok(s.n_raw(63, 0), nb, kv_bytes);
    if (!ok || !act0 || last_out) {
      q_n[s.tail] = (ok || nb != 0) ? nb : (HLS_UINT(5))1;
      q_tag[s.tail] = s.n_raw(70, 69);
      q_zero[s.tail] = !ok;
      s.tail = (s.tail == KV_RQ - 1) ? (HLS_UINT(6))0 : (HLS_UINT(6))(s.tail + 1);
      s.push = true;
      s.reqs++;
      if (!ok) s.refused++;
      s.nxt = false;
      if (ok) {
        s.act = true;
        s.a_addr = s.n_raw(31, 5);  // the beat index (a port's buffer is below 2^32 bytes)
        s.a_n = nb;
        s.a_i = 0;
      }
    }
  }
  mreq_t r;
  if (!s.end && !nxt0 && NB_READ(mreq, r)) {
    if (r[71]) {
      s.end = true;
    } else {
      s.n_raw = r;
      s.nxt = true;
    }
  }
}

// Stage:      kv_rd_respond
// Function:   The queue head's beats in request order: from the read-data channel, or
//             zeros for a refused request (no read was issued), with its tag and last on
//             its final beat, through a two-entry buffer to mrsp; one beat a cycle. The head is an entry of an earlier cycle
//             (the count read here is the one before this cycle's push).
// Golden:     model/dk_mem.py::kv_mem_job
// Latency:    combinational (one trip of kv_mem_loop)
// Interfaces: read data [stream]: rd;
//             responses [stream]: mrsp;
//             order queue [memory]: q_n, q_tag, q_zero;
//             state [level]: s
// Parameters: KV_RQ, TB_DEFECT
template <class RD, class MRSP>
static inline void kv_rd_respond(RD &rd, MRSP &mrsp, kv_rd_s &s, HLS_UINT(5) q_n[KV_RQ],
                                 HLS_UINT(2) q_tag[KV_RQ], bool q_zero[KV_RQ]) {
  const HLS_UINT(2) occ0 = s.o.occ;
  const bool popped = skid_pop(mrsp, s.o, occ0);
  bool pushed = false;
  const bool zero = q_zero[s.head];
  if (s.cnt != 0 && occ0 != 2 && (zero || !rd.empty())) {
    mrsp_t w = 0;
    if (!zero) w(255, 0) = rd.read();
    const bool last = s.k == (HLS_UINT(6))(q_n[s.head] - 1);
    w(257, 256) = (TB_DEFECT == 3 && last) ? (HLS_UINT(2))(q_tag[s.head] ^ 1) : q_tag[s.head];
    w[258] = last;
    skid_push(s.o, w);
    pushed = true;
    s.beats++;
    if (last) {
      s.k = 0;
      s.head = (s.head == KV_RQ - 1) ? (HLS_UINT(6))0 : (HLS_UINT(6))(s.head + 1);
      s.pop = true;
    } else {
      s.k++;
    }
  }
  s.o.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
}

// The write side's state: a burst being read (its count, beats seen, whether it is
// written and whether it failed), the order queue's pointers, the acknowledged beats.
struct kv_wr_s {
  bool end, act, a_chk, a_ok, a_err, push, pop;  // a_chk: the burst word not yet checked
  bool e_pend;  // the burst that ended last cycle failed: counted in errs this cycle
  kvaw_t a_raw;
  HLS_UINT(27) a_addr;  // the next beat index of the burst being written
  HLS_UINT(9) a_n, a_i;
  HLS_UINT(4) cnt, head, tail;
  HLS_UINT(16) acked;
  HLS_UINT(64) bursts, errs;
};

// Stage:      kv_wr_issue
// Function:   Take the next burst word (end ends the write side), check it the next cycle
//             from its register, then its beats to the
//             one with last (contract 3.9: a frame ends at last, never at a count): the
//             first `count` of them to the write-address and write-data channels when the
//             burst is accepted, the rest dropped. The burst fails (SLVERR) when its last
//             is not its count-th beat or a beat's strobes are not all set (such a beat is
//             still written whole: a TAPA memory task has no byte strobes, C27 as revised
//             in K1). At its last beat it enters the order queue with the beats written; a
//             failed burst is counted in errs the next cycle, from a register (e_pend), so
//             no path runs from the beat FIFO's word into the 64-bit counter.
// Golden:     model/dk_mem.py::kv_mem_job
// Latency:    combinational (one trip of kv_mem_loop)
// Interfaces: bursts [stream]: aw;
//             beats [stream]: w;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             order queue [memory]: q_n, q_ok, q_err;
//             bound [static]: kv_bytes;
//             state [level]: s
// Parameters: KV_WQ
template <class AW, class W, class WA, class WD>
static inline void kv_wr_issue(AW &aw, W &w, WA &wa, WD &wd, HLS_UINT(64) kv_bytes,
                               kv_wr_s &s, HLS_UINT(9) q_n[KV_WQ], bool q_ok[KV_WQ],
                               bool q_err[KV_WQ]) {
  if (s.e_pend) s.errs++;  // the burst that ended last cycle (two ends are 3 cycles apart)
  s.e_pend = false;
  kvaw_t a;
  if (!s.act) {  // decided on the start of the cycle: a burst word, or a beat, not both
    if (!s.end && s.cnt < KV_WQ - 1 && NB_READ(aw, a)) {
      if (a[40]) {
        s.end = true;
      } else {
        s.a_raw = a;
        s.a_chk = true;
        s.act = true;
        s.bursts++;
      }
    }
    return;
  }
  if (s.a_chk) {  // the cycle after the burst word: its check, from the register
    s.a_n = (HLS_UINT(9))s.a_raw(39, 32) + 1;
    s.a_ok = kv_wr_ok(s.a_raw(31, 0), s.a_n, kv_bytes);
    s.a_addr = s.a_raw(31, 5);
    s.a_i = 0;
    s.a_err = false;
    s.a_chk = false;
    return;
  }
  const bool write = s.a_ok && s.a_i < s.a_n;
  if (w.empty() || (write && (wa.full() || wd.full()))) return;
  const kvw_t bb = w.read();
  if (write) {
    wa.write((uint64_t)s.a_addr);
    s.a_addr++;
    wd.write((beat_t)bb(255, 0));
  }
  const bool last = bb[288] == 1;
  const bool bad = bb(287, 256) != 0xFFFFFFFFu || (last != (s.a_i == s.a_n - 1));
  s.a_err = s.a_err || bad;
  s.a_i++;
  if (last) {
    const HLS_UINT(9) written = !s.a_ok ? (HLS_UINT(9))0 : s.a_i < s.a_n ? s.a_i : s.a_n;
    q_n[s.tail] = written;
    q_ok[s.tail] = written != 0;
    q_err[s.tail] = s.a_err || !s.a_ok;
    s.tail = (s.tail == KV_WQ - 1) ? (HLS_UINT(4))0 : (HLS_UINT(4))(s.tail + 1);
    s.push = true;
    s.act = false;
    s.e_pend = s.a_err || !s.a_ok;
  }
}

// Stage:      kv_wr_respond
// Function:   Count the beats the write responses acknowledge (one response per AXI burst
//             TAPA formed, which need not be the appender's bursts), and answer the queue
//             head once all its written beats are acknowledged (at once when it wrote
//             none): OKAY, or SLVERR for a failed or refused burst. The head is answered on
//             the count acknowledged by the start of the cycle. async_mmap drops
//             BRESP, so a memory error is not seen here (contract status 5 comes only from
//             this task's own checks).
// Golden:     model/dk_mem.py::kv_mem_job
// Latency:    combinational (one trip of kv_mem_loop)
// Interfaces: write responses [stream]: wr;
//             burst responses [stream]: b;
//             order queue [memory]: q_n, q_ok, q_err;
//             state [level]: s
// Parameters: KV_WQ
template <class WR, class B>
static inline void kv_wr_respond(WR &wr, B &b, kv_wr_s &s, HLS_UINT(9) q_n[KV_WQ],
                                 bool q_ok[KV_WQ], bool q_err[KV_WQ]) {
  // the head is answered on the acknowledged count of the start of the cycle; this
  // cycle's response adds to it for the next (one cycle later, no read-to-write chain)
  HLS_UINT(16) acked = s.acked;
  if (s.cnt != 0) {
    const bool wrote = q_ok[s.head];
    if ((!wrote || s.acked >= q_n[s.head]) &&
        NB_WRITE(b, q_err[s.head] ? (kvb_t)BRESP_SLVERR : (kvb_t)BRESP_OKAY)) {
      if (wrote) acked -= q_n[s.head];
      s.head = (s.head == KV_WQ - 1) ? (HLS_UINT(4))0 : (HLS_UINT(4))(s.head + 1);
      s.pop = true;
    }
  }
  uint8_t x;
  if (NB_READ(wr, x)) acked += (HLS_UINT(16))x + 1;
  s.acked = acked;
}

// Stage:      kv_mem_counters
// Function:   The END tokens on mdone (contract S35, 3.9), counter index in the layer
//             field: 0 read beats returned, 1 read requests, 2 read requests refused
//             (status 7 when any), 3 write bursts, 4 write bursts failed (status 5 when
//             any); the task's status is in its END tokens (3.9 as revised in K1).
// Golden:     model/dk_mem.py::kv_mem_job
// Latency:    5 cycles
// Interfaces: counters [stream]: mdone;
//             state [level]: r, w
// Parameters: none
template <class MDONE>
static void kv_mem_counters(MDONE &mdone, const kv_rd_s &r, const kv_wr_s &w) {
  mdone.write(done_word(UNIT_KV_MEM, ST_OK, PH_END, 0, r.beats));
  mdone.write(done_word(UNIT_KV_MEM, ST_OK, PH_END, 1, r.reqs));
  mdone.write(done_word(UNIT_KV_MEM, r.refused != 0 ? ST_REFUSED : ST_OK, PH_END, 2,
                        r.refused));
  mdone.write(done_word(UNIT_KV_MEM, ST_OK, PH_END, 3, w.bursts));
  mdone.write(done_word(UNIT_KV_MEM, w.errs != 0 ? ST_WRITE : ST_OK, PH_END, 4, w.errs));
}

// Stage:      kv_mem_task
// Function:   One loop serving both sides of the port until both have ended and every
//             request and burst has been answered; then the counters. The order queues
//             are registers (DK_PARTITION): a queue entry is read the cycle after it is
//             written at the earliest, which Vitis HLS cannot see through a memory.
// Golden:     model/dk_mem.py::kv_mem_job
// Latency:    one trip a cycle (II=1) while any side has work
// Loops:      kv_mem_loop: II=1
// Interfaces: requests [stream]: mreq;
//             responses [stream]: mrsp;
//             bursts [stream]: aw;
//             burst beats [stream]: w;
//             burst responses [stream]: b;
//             counters [stream]: mdone;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wr;
//             bound [static]: kv_bytes
// Parameters: KV_RQ, KV_WQ
template <class MREQ, class MRSP, class AW, class W, class B, class MDONE, class RA,
          class RD, class WA, class WD, class WR>
static void kv_mem_task(MREQ &mreq, MRSP &mrsp, AW &aw, W &w, B &b, MDONE &mdone, RA &ra,
                        RD &rd, WA &wa, WD &wd, WR &wr, HLS_UINT(64) kv_bytes) {
  HLS_UINT(5) rq_n[KV_RQ];
  HLS_UINT(2) rq_tag[KV_RQ];
  bool rq_zero[KV_RQ];
  HLS_UINT(9) wq_n[KV_WQ];
  bool wq_ok[KV_WQ], wq_err[KV_WQ];
  DK_PARTITION(rq_n);
  DK_PARTITION(rq_tag);
  DK_PARTITION(rq_zero);
  DK_PARTITION(wq_n);
  DK_PARTITION(wq_ok);
  DK_PARTITION(wq_err);
  kv_rd_s r;
  r.end = r.act = r.nxt = r.push = r.pop = false;
  skid_init(r.o);
  r.a_addr = 0;
  r.n_raw = 0;
  r.a_n = r.a_i = r.n_n = 0;
  r.cnt = r.head = r.tail = r.k = 0;
  r.beats = r.reqs = r.refused = 0;
  kv_wr_s s;
  s.end = s.act = s.a_chk = s.a_ok = s.a_err = s.push = s.pop = false;
  s.e_pend = false;
  s.a_raw = 0;
  s.a_addr = 0;
  s.a_n = s.a_i = 0;
  s.cnt = s.head = s.tail = 0;
  s.acked = 0;
  s.bursts = s.errs = 0;
kv_mem_loop:
  while (!(r.end && !r.nxt && !r.act && r.cnt == 0 && r.o.occ == 0 && s.end && !s.act &&
           s.cnt == 0 && !s.e_pend)) {
    DK_PIPELINE();
    r.push = r.pop = s.push = s.pop = false;
    // the response sides first: they read queue entries of earlier cycles, so no entry
    // written this cycle is read in it (no store-to-load chain through the queue)
    kv_rd_respond(rd, mrsp, r, rq_n, rq_tag, rq_zero);
    kv_wr_respond(wr, b, s, wq_n, wq_ok, wq_err);
    kv_rd_issue(mreq, ra, kv_bytes, r, rq_n, rq_tag, rq_zero);
    kv_wr_issue(aw, w, wa, wd, kv_bytes, s, wq_n, wq_ok, wq_err);
    r.cnt = r.cnt + (r.push ? 1 : 0) - (r.pop ? 1 : 0);
    s.cnt = s.cnt + (s.push ? 1 : 0) - (s.pop ? 1 : 0);
  }
  kv_mem_counters(mdone, r, s);
}
}  // namespace dkm
#endif
