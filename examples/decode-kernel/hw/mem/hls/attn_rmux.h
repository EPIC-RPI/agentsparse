// attn_rmux: the request router of attention engine `eng` (kernel contract 1.2, S23-S26,
// S34; C10, C11 as revised in K1 at c9c7eee). Engine e serves the K/V ports j = e, e + E,
// ...; its requests carry the port in address bits 30:28. The router forwards each request
// to its port's memory task with those bits cleared, returns the responses in request
// order (an order queue: the requests of two frames on two ports interleave), and enforces
// the per-port bound: a request whose port is not this engine's (j >= N_KV, or another
// engine's), whose address has a bit above 30 set, or whose bytes pass kv_bytes, is
// refused: nothing is forwarded, its count of zero beats comes back with its tag and last
// (one beat for a count of 0), and status 9 goes into its END token. The kernel study
// names its golden model/dk_seq.py::rmux, which does not exist at c9c7eee; this study's is
// model/dk_mem.py::rmux_job.
#ifndef ATTN_RMUX_H
#define ATTN_RMUX_H
#include "kv_mem.h"

namespace dkm {  // this study's names (see mem_words.h)

#define ST_BOUND 9  // a K/V read outside its port's image (contract 3.9, K1)
#define RMUX_PORTS (N_KV / RMUX_E)

struct rmux_s {
  bool end, fwd_end, hv, h_ok, push, pop;  // hv: a request held for forwarding
  bool rv;                                 // a request word taken raw, checked next cycle
  mreq_t r1;                               // its value (never checked in its FIFO's cycle)
  bool p9, sent9;                          // the early status-9 token: owed, sent
  HLS_UINT(64) r9;                         // its value: the refused request's number
  skid2_s<mrsp_t> o;                       // the responses' two-entry buffer
  bool hz;                                 // the queue head's fields, registered at the
  HLS_UINT(8) hk;                          // end of each cycle (the response side reads
  HLS_UINT(5) hn;                          // no queue memory: its port select is a
  HLS_UINT(2) htag;                        // register, so its FIFO reads are not late)
  mreq_t h;
  HLS_UINT(8) h_k, end_k;
  HLS_UINT(6) cnt, head, tail, k;
  HLS_UINT(64) busy, refused, reqs;
};

// Stage:      rmux_port
// Function:   The engine-local port of a request (global port j = addr[30:28] is local port
//             j / E of engine j % E) and whether it is served: j below N_KV and this
//             engine's, addr[63:31] zero, addr[27:0] + 32 beats at most kv_bytes, and a
//             shape the port serves (kv_req_shape: 1 to 16 beats, aligned, inside 4 KiB),
//             so that every refusal is this unit's and carries its early token (a review).
// Golden:     model/dk_mem.py::rmux_route
// Latency:    combinational
// Interfaces: request [level]: r;
//             engine and bound [static]: eng, kv_bytes;
//             port [level]: k, return
// Parameters: N_KV, RMUX_E, TB_DEFECT
static inline bool rmux_port(const mreq_t &r, HLS_UINT(32) eng, HLS_UINT(32) kv_bytes,
                             HLS_UINT(8) &k) {
  const HLS_UINT(3) j = r(30, 28);
  const HLS_UINT(64) end = (HLS_UINT(64))r(27, 0) + (HLS_UINT(64))r(68, 64) * BEAT_BYTES;
  k = j / RMUX_E;
  return j < N_KV && (j % RMUX_E) == eng && r(63, 31) == 0 &&
         kv_req_shape((HLS_UINT(64))r(27, 0), r(68, 64)) &&
         (end <= kv_bytes || TB_DEFECT == 7);  // TB_DEFECT 7: no bound (negative control)
}

// Stage:      rmux_issue
// Function:   Forward the held request to its port (or drop it, refused) and queue (port,
//             beats, tag, refused); check the raw request word (r1, taken in an earlier
//             cycle) into the hold when the hold was empty at the start of the cycle; take
//             the next request word raw into r1 when r1 was empty at the start of the
//             cycle and the queue has room for it and the held one (no FIFO access waits on
//             another's result in the same cycle, and no FIFO's word is checked in the
//             cycle it is read): one request every two cycles, a request of two beats or
//             more keeps its port's beat rate.
//             On the eoc word, forward an eoc to every port, one a cycle.
// Golden:     model/dk_mem.py::rmux_job
// Latency:    combinational (one trip of rmux_loop)
// Interfaces: requests [stream]: areq;
//             port requests [stream]: mreq (RMUX_PORTS of them);
//             order queue [memory]: q_k, q_n, q_tag, q_zero;
//             engine and bound [static]: eng, kv_bytes;
//             state [level]: s
// Parameters: RMUX_PORTS, KV_RQ
template <class AREQ, class MREQ>
static inline void rmux_issue(AREQ &areq, MREQ &mreq, HLS_UINT(32) eng,
                              HLS_UINT(32) kv_bytes, rmux_s &s, HLS_UINT(8) q_k[KV_RQ],
                              HLS_UINT(5) q_n[KV_RQ], HLS_UINT(2) q_tag[KV_RQ],
                              bool q_zero[KV_RQ]) {
  if (s.end && !s.fwd_end) {
    bool sent = false;
    for (int32_t p = 0; p < RMUX_PORTS; p++) {
      HLS_UNROLL();
      if (p == s.end_k) sent = NB_WRITE(mreq[p], (mreq_t)1 << 71);
    }
    if (sent) s.end_k++;
    if (sent && s.end_k == RMUX_PORTS) s.fwd_end = true;
    return;
  }
  const bool hv0 = s.hv, rv0 = s.rv;  // refill only a hold, a raw word, empty at the start
  if (hv0 && !(s.p9 && !s.h_ok)) {  // a refusal is queued only once its early token went out,
    bool sent = !s.h_ok;            // so the token precedes the first zero beat (3.9 item 7)
    mreq_t f = s.h;
    f(30, 28) = 0;
    for (int32_t p = 0; p < RMUX_PORTS; p++) {
      HLS_UNROLL();
      if (s.h_ok && p == s.h_k) sent = NB_WRITE(mreq[p], f);
    }
    if (sent) {
      const HLS_UINT(5) nb = s.h(68, 64);
      q_k[s.tail] = s.h_k;
      q_n[s.tail] = (s.h_ok || nb != 0) ? nb : (HLS_UINT(5))1;
      q_tag[s.tail] = s.h(70, 69);
      q_zero[s.tail] = !s.h_ok;
      s.tail = (s.tail == KV_RQ - 1) ? (HLS_UINT(6))0 : (HLS_UINT(6))(s.tail + 1);
      s.push = true;
      s.hv = false;
    }
  }
  if (rv0 && !hv0) {  // the raw word, checked from its register into the empty hold
    if (s.r1[71]) {
      s.end = true;  // every request before it has left the hold
    } else {
      s.h = s.r1;
      s.h_ok = rmux_port(s.r1, eng, kv_bytes, s.h_k);
      s.hv = true;
      s.reqs++;
      if (!s.h_ok) s.refused++;
      if (!s.h_ok && !s.sent9) {  // the call's first refusal: an early token (3.9, item 7)
        s.p9 = true;
        s.sent9 = true;
        s.r9 = s.reqs;
      }
    }
    s.rv = false;
  }
  // room in the queue for this word and a held one: at most KV_RQ - 2 queued, as when the
  // word went straight into the hold
  const bool room = hv0 ? s.cnt < KV_RQ - 3 : s.cnt < KV_RQ - 2;
  mreq_t r;
  if (!rv0 && !s.end && room && NB_READ(areq, r)) {
    s.r1 = r;
    s.rv = true;
  }
}

// Stage:      rmux_respond
// Function:   The queue head's beats in request order, from its port's two-entry buffer
//             unchanged (kv_mem returns the request's tag and last), or zeros with its tag
//             and last for a refused request, through a two-entry buffer to arsp; every
//             port's buffer refills from its response stream on its own fill, so no FIFO
//             access depends on the port the head names. One beat a cycle.
// Golden:     model/dk_mem.py::rmux_job
// Latency:    combinational (one trip of rmux_loop)
// Interfaces: port responses [stream]: mrsp (RMUX_PORTS of them);
//             port buffers [level]: pb;
//             responses [stream]: arsp;
//             order queue [memory]: q_k, q_n, q_tag, q_zero;
//             state [level]: s
// Parameters: RMUX_PORTS, KV_RQ
template <class MRSP, class ARSP>
static inline void rmux_respond(MRSP &mrsp, ARSP &arsp, rmux_s &s, skid2_s<mrsp_t> pb[RMUX_PORTS],
                                HLS_UINT(8) q_k[KV_RQ], HLS_UINT(5) q_n[KV_RQ],
                                HLS_UINT(2) q_tag[KV_RQ], bool q_zero[KV_RQ]) {
  HLS_UINT(2) o0[RMUX_PORTS];
  for (int32_t p = 0; p < RMUX_PORTS; p++) {
    HLS_UNROLL();
    o0[p] = pb[p].occ;
  }
  // the head's beat from its port's buffer as it was at the start of the cycle (registers;
  // no FIFO access depends on the head), read before this cycle's refills: a refill writes
  // the entry not read next, so the word is the same, and no path runs from a response
  // FIFO through the buffer to the head's last and the queue
  const bool zero = s.hz;
  const HLS_UINT(8) kh = s.hk;
  bool have = zero;
  mrsp_t w = 0;
  for (int32_t p = 0; p < RMUX_PORTS; p++) {
    HLS_UNROLL();
    if (!zero && p == kh && o0[p] != 0) {
      have = true;
      w = pb[p].rd1 ? pb[p].d1 : pb[p].d0;
    }
  }
  // every port's buffer refilled from its response stream on its own fill at the start of
  // the cycle
  bool in[RMUX_PORTS];
  for (int32_t p = 0; p < RMUX_PORTS; p++) {
    HLS_UNROLL();
    mrsp_t x = 0;
    in[p] = false;
    if (o0[p] != 2) in[p] = NB_READ(mrsp[p], x);
    if (in[p]) skid_push(pb[p], x);
  }
  const HLS_UINT(2) occ0 = s.o.occ;
  const bool popped = skid_pop(arsp, s.o, occ0);
  bool pushed = false;
  const bool take = s.cnt != 0 && occ0 != 2 && have;
  if (take) {
    const bool last = zero ? s.k == (HLS_UINT(6))(s.hn - 1) : w[258] == 1;
    if (zero) {
      w(257, 256) = s.htag;
      w[258] = last;
    }
    skid_push(s.o, w);
    pushed = true;
    if (last) {
      s.k = 0;
      s.head = (s.head == KV_RQ - 1) ? (HLS_UINT(6))0 : (HLS_UINT(6))(s.head + 1);
      s.pop = true;
    } else {
      s.k++;
    }
  }
  s.o.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  for (int32_t p = 0; p < RMUX_PORTS; p++) {
    HLS_UNROLL();
    const bool took = take && !zero && p == kh;
    if (took) pb[p].rd1 = !pb[p].rd1;
    pb[p].occ = o0[p] + (in[p] ? 1 : 0) - (took ? 1 : 0);
  }
}

// Stage:      rmux_task
// Function:   One loop until the eoc is forwarded and every request answered; at the
//             call's first refusal an early token on rdone (status 9, phase 0, value the
//             refused request's number, from 1: contract 3.9 item 7, so the sequencer
//             sees it at the next barrier); then the END tokens (counter index in the
//             layer field): 0 cycles with a request outstanding (contract 3.9), 1
//             requests, 2 requests refused (status 9 when any).
// Golden:     model/dk_mem.py::rmux_job
// Latency:    one trip a cycle (II=1)
// Loops:      rmux_loop: II=1
// Interfaces: requests [stream]: areq;
//             responses [stream]: arsp;
//             port requests [stream]: mreq;
//             port responses [stream]: mrsp;
//             counters [stream]: rdone;
//             engine and bound [static]: eng, kv_bytes
// Parameters: RMUX_PORTS, KV_RQ
template <class AREQ, class ARSP, class MREQ, class MRSP, class RDONE>
static void rmux_task(AREQ &areq, ARSP &arsp, MREQ &mreq, MRSP &mrsp,
                      RDONE &rdone, HLS_UINT(32) eng, HLS_UINT(32) kv_bytes) {
  HLS_UINT(8) q_k[KV_RQ];
  HLS_UINT(5) q_n[KV_RQ];
  HLS_UINT(2) q_tag[KV_RQ];
  bool q_zero[KV_RQ];
  DK_PARTITION(q_k);
  DK_PARTITION(q_n);
  DK_PARTITION(q_tag);
  DK_PARTITION(q_zero);
  skid2_s<mrsp_t> pb[RMUX_PORTS];  // a two-entry buffer per port's response stream
  DK_PARTITION(pb);
  for (int32_t p = 0; p < RMUX_PORTS; p++) {
    HLS_UNROLL();
    skid_init(pb[p]);
  }
  rmux_s s;
  s.end = s.fwd_end = s.hv = s.h_ok = s.push = s.pop = false;
  s.rv = false;
  s.r1 = 0;
  s.p9 = s.sent9 = false;
  s.r9 = 0;
  skid_init(s.o);
  s.hz = false;
  s.hk = 0;
  s.hn = 0;
  s.htag = 0;
  s.h = 0;
  s.h_k = s.end_k = 0;
  s.cnt = s.head = s.tail = s.k = 0;
  s.busy = s.refused = s.reqs = 0;
rmux_loop:
  while (!(s.fwd_end && s.cnt == 0 && s.o.occ == 0 && !s.p9)) {  // (kv_mem sends no beat unasked)
    DK_PIPELINE();
    s.push = s.pop = false;
    if (s.cnt != 0) s.busy++;
    if (s.p9 && NB_WRITE(rdone, done_word(UNIT_RMUX, ST_BOUND, 0, 0, s.r9))) s.p9 = false;
    rmux_respond(mrsp, arsp, s, pb, q_k, q_n, q_tag, q_zero);  // first: earlier cycles' entries
    rmux_issue(areq, mreq, eng, kv_bytes, s, q_k, q_n, q_tag, q_zero);
    s.cnt = s.cnt + (s.push ? 1 : 0) - (s.pop ? 1 : 0);
    s.hz = q_zero[s.head];
    s.hk = q_k[s.head];
    s.hn = q_n[s.head];
    s.htag = q_tag[s.head];
  }
  rdone.write(done_word(UNIT_RMUX, ST_OK, PH_END, 0, s.busy));
  rdone.write(done_word(UNIT_RMUX, ST_OK, PH_END, 1, s.reqs));
  rdone.write(done_word(UNIT_RMUX, s.refused != 0 ? ST_BOUND : ST_OK, PH_END, 2, s.refused));
}
}  // namespace dkm
#endif
