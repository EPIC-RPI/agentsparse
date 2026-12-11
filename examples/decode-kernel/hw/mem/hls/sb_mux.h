// sb_mux: the small-buffer masters (the kernel's design of 2026-11-28, relayed: units
// sb_rd 23 on buffer sba, sb_rw 24 on buffer sbb; streams S41-S44). A platform gives a
// kernel at most 33 HBM masters, and at l1b 23 weight readers and 8 K/V ports take 31, so
// every small table sits on two masters, each serving three clients over a request /
// response pair:
//   sba (read only):  client 0 e_rd (embedding rows, forced tokens), 1 g_rd (gain rows),
//                     2 t_rd (kvtab entries);
//   sbb (read/write): client 0 r_rd (RoPE rows), 1 p_wr (dump records), 2 dk_seq (stat).
// A request word (256 bits and last at bit 256): [31:0] the absolute byte offset in the
// buffer, [47:32] beats (1 .. 65,535), [48] write, [49] end of call. A write's data beats
// follow on the same stream, last on the final one (the header then has last 0; a read or
// end-of-call header has last 1). A read is answered with `beats` data beats, then one
// status word with last ([7:0] status 0, 8 or 9, [23:16] the client index); a write with
// the status word alone. A client has one request outstanding; the master takes one whole
// request at a time, round-robin over the clients with a request waiting, and ends after
// every client's end-of-call request (no done token of its own).
//
// Each master is two tasks (2026-11-28: one request and one response stream cross the die
// boundary of the 1B floorplan instead of three of each). The ARBITER (sb_arb_rd, sb_arb_rw;
// placed with the clients) takes the three request streams, grants one whole request at a
// time and forwards it tagged with its client on one stream (xreq), and routes the answers
// on one stream (xrsp) back to that client. The SERVER (sb_rd, sb_rw: the names, unit ids and
// floorplan pins stay with the task that owns the AXI master) serves the tagged requests.
// A tagged request word: [49:0] as the client's header, [51:50] the client. On sba it is
// 52 bits and nothing follows it (sba takes no write: the arbiter reads and drops a write's
// data, the server refuses it with status 9); on sbb it is the 257-bit header (last at bit
// 256, 0 when a write's data follow) and a write's data words follow, as sent.
#ifndef SB_MUX_H
#define SB_MUX_H
#include "mem_words.h"

namespace dkm {  // this study's names (see mem_words.h)

#define SB_CLIENTS 3                 // clients of each master
#define SB_STAT_OK 0
#define SB_STAT_FRAME 8              // a write whose data frame is not `beats` long
#define SB_STAT_BOUND 9              // a request outside the client's regions (3.9)
typedef wbeat_t sbw_t;               // S41-S44: a beat and last; the link's answers (xrsp)
typedef HLS_UINT(52) sbqa_t;         // sba's tagged request (xreq): one word a request
typedef sbw_t sbqb_t;                // sbb's tagged request: the header, then a write's data
#define SBX_CLIENT_LO 50             // [51:50] the client of a tagged request word
// The depth every response stream must have (contract 3.10, dk_pack.sb_rsp_words): its
// client's largest response, data beats and the status word, so that a master answering
// one client never waits on that client's stalled output while the others wait on it.
// Per client: sba e_rd 1 + EMB_ROW_BEATS, g_rd 1 + D_MODEL / 8, t_rd 1 + TAB_BEATS; sbb
// r_rd 1 + HEAD_DIM / 8, d_probe 1, dk_seq 1 (l1b: 66, 257, 161; 9, 1, 1). A
// tapa::streams of one depth takes the largest:
#define SB_MAX3(a, b, c) ((a) > (b) ? ((a) > (c) ? (a) : (c)) : ((b) > (c) ? (b) : (c)))
#define SBA_RSP_DEPTH (1 + SB_MAX3(2 + D_MODEL / 32, D_MODEL / 8, N_KV * (96 + 8 * HEAD_DIM + 32) / 32))
#define SBB_RSP_DEPTH (1 + HEAD_DIM / 8)

struct sb_hdr_s {
  HLS_UINT(32) off;
  HLS_UINT(16) beats;
  bool write, eoc, last;
  HLS_UINT(2) client;  // a tagged request's (sbx_hdr); 0 in a client's header
};

// Stage:      sb_req_word
// Function:   A request header word: offset, beats, write, end of call; last unless a
//             write (its data follow on the same stream).
// Golden:     model/dk_mem.py::sb_req_word
// Latency:    combinational
// Interfaces: request [level]: off, beats, write, eoc;
//             word [level]: return
// Parameters: none
static inline sbw_t sb_req_word(HLS_UINT(32) off, HLS_UINT(16) beats, bool write, bool eoc) {
  sbw_t w = 0;
  w(31, 0) = off;
  w(47, 32) = beats;
  w[48] = write;
  w[49] = eoc;
  w[256] = !write;  // a write's data follows: its header is not the frame's last word
  return w;
}

// Stage:      sb_hdr
// Function:   A request header word's fields.
// Golden:     model/dk_mem.py::sb_req_word
// Latency:    combinational
// Interfaces: word [level]: w;
//             fields [level]: return
// Parameters: none
static inline sb_hdr_s sb_hdr(const sbw_t &w) {
  sb_hdr_s h;
  h.off = w(31, 0);
  h.beats = w(47, 32);
  h.write = w[48];
  h.eoc = w[49];
  h.last = w[256];
  h.client = 0;
  return h;
}

// Stage:      sbx_last
// Function:   Whether a tagged request word ends its request: sbb's last bit (the top bit
//             of its 257); on sba always (one 52-bit word a request).
// Golden:     model/dk_mem.py::sbx_fields
// Latency:    combinational
// Interfaces: word [level]: w;
//             last [level]: return
// Parameters: none
template <class Q>
static inline bool sbx_last(const Q &w) {
  return Q::width > 256 ? (bool)w[Q::width - 1] : true;
}

// Stage:      sbx_hdr
// Function:   A tagged request word's fields: offset, beats, write, end of call, the client
//             at [51:50], last (sbx_last).
// Golden:     model/dk_mem.py::sbx_fields
// Latency:    combinational
// Interfaces: word [level]: w;
//             fields [level]: return
// Parameters: none
template <class Q>
static inline sb_hdr_s sbx_hdr(const Q &w) {
  sb_hdr_s h;
  h.off = w(31, 0);
  h.beats = w(47, 32);
  h.write = w[48];
  h.eoc = w[49];
  h.client = w(SBX_CLIENT_LO + 1, SBX_CLIENT_LO);
  h.last = sbx_last(w);
  return h;
}

// Stage:      sbx_tag
// Function:   The tagged request word of a client's header: its [49:0], the client at
//             [51:50], and on sbb last (0 when a write's data follow on the link).
// Golden:     model/dk_mem.py::sbx_req_word
// Latency:    combinational
// Interfaces: header [level]: w, client, last;
//             word [level]: return
// Parameters: none
template <class Q>
static inline Q sbx_tag(const sbw_t &w, HLS_UINT(2) client, bool last) {
  Q q = 0;
  q(SBX_CLIENT_LO - 1, 0) = w(SBX_CLIENT_LO - 1, 0);
  q(SBX_CLIENT_LO + 1, SBX_CLIENT_LO) = client;
  if (Q::width > 256) q[Q::width - 1] = last;  // sbb's last; sba's word has none
  return q;
}

// Stage:      sb_status_word
// Function:   A response's status word: status, client index, last.
// Golden:     model/dk_mem.py::sb_status_word
// Latency:    combinational
// Interfaces: status [level]: st, client;
//             word [level]: return
// Parameters: none
static inline sbw_t sb_status_word(byte_t st, byte_t client) {
  sbw_t w = 0;
  w(7, 0) = st;
  w(23, 16) = client;
  w[256] = 1;
  return w;
}

// Stage:      sb_in
// Function:   Whether bytes [off, off + bytes) lie wholly inside the region [base, base +
//             size).
// Golden:     model/dk_mem.py::sb_region_ok
// Latency:    combinational
// Interfaces: request [level]: off, bytes;
//             region [static]: base, size;
//             inside [level]: return
// Parameters: none
static inline bool sb_in(HLS_UINT(64) off, HLS_UINT(64) bytes, HLS_UINT(64) base,
                         HLS_UINT(64) size) {
  return off >= base && off + bytes <= base + size;
}

// Stage:      sb_region_ok
// Function:   Whether a request of client `c` of master M (0 sba, 1 sbb) lies wholly
//             inside one of that client's regions (the configuration's constants,
//             model/config.py small_regions), is beat aligned and asks at least one beat.
// Golden:     model/dk_mem.py::sb_region_ok
// Latency:    combinational
// Interfaces: request [level]: c, off, beats;
//             accepted [level]: return
// Parameters: SBA_EMB_BASE, SBA_EMB_BYTES, SBA_TOK_BASE, SBA_TOK_BYTES, SBA_GAIN_BASE,
//             SBA_GAIN_BYTES, SBA_TAB_BASE, SBA_TAB_BYTES, SBB_ROPE_BASE, SBB_ROPE_BYTES,
//             SBB_STAT_BASE, SBB_STAT_BYTES, SBB_DUMP_BASE, SBB_DUMP_BYTES
template <int M>
static inline bool sb_region_ok(HLS_UINT(8) c, HLS_UINT(32) off, HLS_UINT(16) beats) {
  const HLS_UINT(64) b = (HLS_UINT(64))beats * BEAT_BYTES;
  bool in = false;
  if (M == 0) {
    in = c == 0 ? (sb_in(off, b, SBA_EMB_BASE, SBA_EMB_BYTES) ||
                   sb_in(off, b, SBA_TOK_BASE, SBA_TOK_BYTES))
         : c == 1 ? sb_in(off, b, SBA_GAIN_BASE, SBA_GAIN_BYTES)
                  : sb_in(off, b, SBA_TAB_BASE, SBA_TAB_BYTES);
  } else {
    in = c == 0 ? sb_in(off, b, SBB_ROPE_BASE, SBB_ROPE_BYTES)
         : c == 1 ? sb_in(off, b, SBB_DUMP_BASE, SBB_DUMP_BYTES)
                  : sb_in(off, b, SBB_STAT_BASE, SBB_STAT_BYTES);
  }
  return in && off(4, 0) == 0 && beats != 0;
}

// Stage:      sb_serve_read
// Function:   One read request of client c (the server): beat indices beat0 .. beat0 + n - 1
//             to the read-address channel ahead of the data (none when refused), each
//             returned beat (a zero beat when refused) to the link's answers, then the status
//             word with last, naming c.
// Golden:     model/dk_mem.py::sb_srv_job
// Latency:    n beats at one a cycle plus the memory's round trip
// Loops:      sb_rd_beats: II=1
// Interfaces: answers [stream]: xrsp;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             request [static]: beat0, n, ok, st, c
// Parameters: none
template <class XRSP, class RA, class RD>
static void sb_serve_read(XRSP &xrsp, RA &ra, RD &rd, baddr_t beat0, len_t n, bool ok, byte_t st,
                          byte_t c) {
  len_t i_req = 0, i_rsp = 0;
  skid2_s<sbw_t> k;
  skid_init(k);
sb_rd_beats:
  while (i_rsp <= n || (ok && i_req < n) || k.occ != 0) {  // n beats and the status word
    DK_PIPELINE();
    if (ok && i_req < n && NB_WRITE(ra, (uint64_t)(beat0 + i_req))) i_req++;
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(xrsp, k, occ0);
    bool pushed = false;
    const bool data = i_rsp < n;
    if (i_rsp <= n && occ0 != 2 && (!data || !ok || !rd.empty())) {
      sbw_t w = 0;
      if (!data) w = sb_status_word(st, c);
      else if (ok) w(255, 0) = rd.read();
      skid_push(k, w);
      pushed = true;
      i_rsp++;
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
}

// Stage:      sb_serve_write
// Function:   One write request of client c (the server): its data words from the link's
//             requests to their last (none when the header carried last), word i < beats to
//             beat beat0 + i on the write channels when accepted (else dropped); then, every
//             written beat acknowledged, the status word naming c: 9 when refused, else 8
//             when the frame is not `beats` words, else 0. A status-8 frame shorter than
//             `beats` has its words written (the server cannot know the length before the
//             last).
// Golden:     model/dk_mem.py::sb_srv_job
// Latency:    the frame's words, one every cycle the write channels take them, plus the
//             write responses' round trip
// Loops:      sb_wr_beats: II=1
// Interfaces: requests [stream]: xreq;
//             answers [stream]: xrsp;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wb;
//             request [static]: beat0, beats, ok, hdr_last, c
// Parameters: none
template <class Q, class XREQ, class XRSP, class WA, class WD, class WB>
static void sb_serve_write(XREQ &xreq, XRSP &xrsp, WA &wa, WD &wd, WB &wb, baddr_t beat0,
                           len_t beats, bool ok, bool hdr_last, byte_t c) {
  bool more = !hdr_last, pend = false, a_sent = false, d_sent = false;
  bool bad_len = hdr_last && beats != 0;
  len_t i = 0;
  HLS_UINT(32) written = 0, acked = 0;
  baddr_t pa = 0;
  beat_t pd = 0;
sb_wr_beats:
  while (more || pend || acked < written) {
    DK_PIPELINE();
    uint8_t x;
    if (acked < written && NB_READ(wb, x)) acked += (HLS_UINT(32))x + 1;  // this request's
    const bool pend0 = pend;
    if (pend0) {
      if (!a_sent) a_sent = NB_WRITE(wa, (uint64_t)pa);
      if (!d_sent) d_sent = NB_WRITE(wd, pd);
      if (a_sent && d_sent) pend = false;
    } else if (more) {
      Q w;
      if (NB_READ(xreq, w)) {
        const bool last = sbx_last(w);
        if (ok && i < beats) {
          pa = beat0 + i;
          pd = (beat_t)w;  // sbb: the data beat below last (sba: never a data word)
          a_sent = NB_WRITE(wa, (uint64_t)pa);
          d_sent = NB_WRITE(wd, pd);
          pend = !(a_sent && d_sent);
          written++;
        }
        if (last != (i == beats - 1)) bad_len = true;  // early, or not at `beats`
        i++;
        more = !last;
      }
    }
  }
  const byte_t st = !ok ? (byte_t)SB_STAT_BOUND : bad_len ? (byte_t)SB_STAT_FRAME : (byte_t)0;
  xrsp.write(sb_status_word(st, c));
}

// Stage:      sb_srv_task
// Function:   The server of master M (0 sba, 1 sbb): tagged requests from xreq one whole
//             request at a time until the end of call, each served for the client in its
//             tag: status 9 (nothing read or written) for a request outside that client's
//             regions, not beat aligned or of zero beats, for a write to the read-only master
//             (M 0), and for a write by sbb's reader (client 0: so that a status-8 write,
//             which leaves the beats before last written, can touch only the stat and dump
//             regions); else a read or a write served as above. TB_DEFECT 9 offsets every
//             access by one beat, 10 refuses every read (the clients' stub path).
// Golden:     model/dk_mem.py::sb_srv_job
// Latency:    the sum of its requests, a few cycles each besides their beats
// Loops:      sb_srv_reqs: one request a trip (pipeline off)
// Interfaces: requests [stream]: xreq;
//             answers [stream]: xrsp;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wb
// Parameters: TB_DEFECT
template <int M, class Q, class XREQ, class XRSP, class RA, class RD, class WA, class WD, class WB>
static void sb_srv_task(XREQ &xreq, XRSP &xrsp, RA &ra, RD &rd, WA &wa, WD &wd, WB &wb) {
sb_srv_reqs:
  for (;;) {
    DK_PIPELINE_OFF();
    const Q hw = xreq.read();  // the server's one input: it has nothing outstanding here
    const sb_hdr_s h = sbx_hdr(hw);
    if (h.eoc) break;
    const byte_t c = h.client;
    const bool ok = sb_region_ok<M>(c, h.off, h.beats) && (M == 1 || !h.write) &&
                    (M == 0 || c != 0 || !h.write) && !(TB_DEFECT == 10 && !h.write);
    const baddr_t beat0 = (baddr_t)(h.off / BEAT_BYTES) + (TB_DEFECT == 9 ? 1 : 0);
    if (h.write) {
      sb_serve_write<Q>(xreq, xrsp, wa, wd, wb, beat0, h.beats, ok && M == 1, h.last, c);
    } else {
      sb_serve_read(xrsp, ra, rd, beat0, h.beats, ok, ok ? (byte_t)SB_STAT_OK : (byte_t)SB_STAT_BOUND, c);
    }
  }
}

// Stage:      sb_pick
// Function:   The next client, round-robin from rr over those not ended with a request
//             word waiting; SB_CLIENTS when none.
// Golden:     model/dk_mem.py::sb_arb_grant
// Latency:    combinational
// Interfaces: requests [stream]: req;
//             state [level]: ended, rr;
//             client [level]: return
// Parameters: SB_CLIENTS
template <class REQ>
static inline HLS_UINT(8) sb_pick(REQ &req, const bool ended[SB_CLIENTS], HLS_UINT(8) rr) {
  bool av[SB_CLIENTS];
  for (int k = 0; k < SB_CLIENTS; k++) {
    HLS_UNROLL();
    av[k] = !ended[k] && !req[k].empty();
  }
  HLS_UINT(8) c = SB_CLIENTS;
  for (int j = SB_CLIENTS - 1; j >= 0; j--) {  // the first from rr wins: scanned last
    HLS_UNROLL();
    const int32_t k = (int32_t)rr + j < SB_CLIENTS ? (int32_t)rr + j : (int32_t)rr + j - SB_CLIENTS;
    if (av[k]) c = k;
  }
  return c;
}

// Stage:      sb_arb_frame
// Function:   The data words of client C's write, to their last: forwarded to the link as
//             sent (sbb, M 1), or read and dropped (sba, M 0: the server refuses the write).
// Golden:     model/dk_mem.py::sb_arb_grant
// Latency:    one word a cycle (the client holds its frame before its header, 3.10)
// Loops:      sb_arb_words: II=1
// Interfaces: requests [stream]: req;
//             link requests [stream]: xreq
// Parameters: none
template <int C, int M, class Q, class REQ, class XREQ>
static void sb_arb_frame(REQ &req, XREQ &xreq) {
  auto &&in = req[C];  // a TAPA istreams element is a value on the host
  bool got = false;    // the frame's last word taken
  skid2_s<sbw_t> k;
  skid_init(k);
sb_arb_words:
  while (!got || k.occ != 0) {
    DK_PIPELINE();
    HLS_UINT(2) occ0 = k.occ;
    bool popped = false;
    if (M == 1) popped = skid_pop(xreq, k, occ0);
    else if (occ0 != 0) popped = true;  // sba: the word is dropped
    bool pushed = false;
    if (!got && occ0 != 2 && !in.empty()) {
      const sbw_t w = in.read();
      skid_push(k, w);
      pushed = true;
      got = w[256];
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
}

// Stage:      sb_arb_route
// Function:   One answer from the link to client C: its words to the one with last (a
//             read's beats, then the status word; a write's status word alone).
// Golden:     model/dk_mem.py::sb_arb_route
// Latency:    one word a cycle
// Loops:      sb_arb_rsp: II=1
// Interfaces: link answers [stream]: xrsp;
//             answers [stream]: rsp
// Parameters: none
template <int C, class RSP, class XRSP>
static void sb_arb_route(RSP &rsp, XRSP &xrsp) {
  auto &&out = rsp[C];  // a TAPA ostreams element is a value on the host
  bool got = false;     // the status word taken from the link
  skid2_s<sbw_t> k;
  skid_init(k);
sb_arb_rsp:
  while (!got || k.occ != 0) {  // every read guarded: the loop never stalls
    DK_PIPELINE();
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(out, k, occ0);
    bool pushed = false;
    if (!got && occ0 != 2 && !xrsp.empty()) {
      const sbw_t w = xrsp.read();
      skid_push(k, w);
      pushed = true;
      got = w[256];
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
}

// Stage:      sb_arb_task
// Function:   The arbiter of master M: grants one whole request at a time until every client
//             has ended, round-robin from the client after the last one granted (sb_pick):
//             the picked client's header; an end of call ends that client; else the header
//             tagged with the client on the link, a write's data words behind it
//             (sb_arb_frame), then the server's answer routed to that client
//             (sb_arb_route) before the next grant; after the last client ended, one
//             end-of-call word on the link. TB_DEFECT 8 routes the second read's answer to
//             the next client, 12 tags every request with the next client (negative
//             controls).
// Golden:     model/dk_mem.py::sb_arb_grant
// Latency:    the sum of its requests: each its forwarded words, the server's answer and a
//             few cycles
// Loops:      sb_arb_reqs: one request a trip (pipeline off)
// Interfaces: requests [stream]: req;
//             answers [stream]: rsp;
//             link requests [stream]: xreq;
//             link answers [stream]: xrsp
// Parameters: SB_CLIENTS, TB_DEFECT
template <int M, class Q, class REQ, class RSP, class XREQ, class XRSP>
static void sb_arb_task(REQ &req, RSP &rsp, XREQ &xreq, XRSP &xrsp) {
  bool ended[SB_CLIENTS];
  for (int k = 0; k < SB_CLIENTS; k++) {
    HLS_UNROLL();
    ended[k] = false;
  }
  HLS_UINT(8) rr = 0;
  HLS_UINT(32) reads = 0;
sb_arb_reqs:
  for (;;) {
    DK_PIPELINE_OFF();
    bool all = true;
    for (int k = 0; k < SB_CLIENTS; k++) {
      HLS_UNROLL();
      all = all && ended[k];
    }
    if (all) break;
    const HLS_UINT(8) c = sb_pick(req, ended, rr);
    if (c == SB_CLIENTS) continue;
    sbw_t hw = 0;  // waiting (sb_pick saw it), and only this task reads it
    if (c == 0) hw = req[0].read();
    else if (c == 1) hw = req[1].read();
    else hw = req[2].read();
    rr = c == SB_CLIENTS - 1 ? (HLS_UINT(8))0 : (HLS_UINT(8))(c + 1);
    const sb_hdr_s h = sb_hdr(hw);
    if (h.eoc) {
      ended[c] = true;
      continue;
    }
    const HLS_UINT(8) nx = c == SB_CLIENTS - 1 ? (HLS_UINT(8))0 : (HLS_UINT(8))(c + 1);
    xreq.write(sbx_tag<Q>(hw, TB_DEFECT == 12 ? nx : c, h.last));
    if (h.write && !h.last) {
      if (c == 0) sb_arb_frame<0, M, Q>(req, xreq);
      else if (c == 1) sb_arb_frame<1, M, Q>(req, xreq);
      else sb_arb_frame<2, M, Q>(req, xreq);
    }
    const HLS_UINT(8) to = TB_DEFECT == 8 && !h.write && reads == 1 ? nx : c;
    if (to == 0) sb_arb_route<0>(rsp, xrsp);
    else if (to == 1) sb_arb_route<1>(rsp, xrsp);
    else sb_arb_route<2>(rsp, xrsp);
    if (!h.write) reads++;
  }
  xreq.write(sbx_tag<Q>(sb_req_word(0, 0, false, true), 0, true));
}
}  // namespace dkm
#endif
