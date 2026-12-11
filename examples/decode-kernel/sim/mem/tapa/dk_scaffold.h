// Test scaffolding of the memory tasks' TAPA graphs: sources that replay a golden stream
// from memory and sinks that store a stream to memory, one word per 512-bit element (bits
// 512 and up, the last bit of S36/S37, in a second 32-bit buffer). Not kernel tasks.
#ifndef DK_SCAFFOLD_H
#define DK_SCAFFOLD_H
#include "dk_mem_tasks.h"

using namespace dkm;  // test scaffolding only

typedef ap_uint<512> bus_t;

// Sources and sinks on async_mmap (one beat address a cycle, bursts merged by TAPA), so
// that the scaffolding keeps one word a cycle and does not hide the task's rate.
#define DK_SRC(NAME, T)                                                              \
  void NAME(tapa::async_mmap<bus_t> &src, uint32_t n, tapa::ostream<T> &s) {         \
    for (uint32_t i_req = 0, i_rsp = 0; i_rsp < n;) {                                \
      _Pragma("HLS pipeline II = 1") if (i_req < n && src.read_addr.try_write(i_req)) \
          i_req++;                                                                   \
      if (!src.read_data.empty() && !s.full()) {                                     \
        s.write((T)src.read_data.read());                                            \
        i_rsp++;                                                                     \
      }                                                                              \
    }                                                                                \
  }
#define DK_SNK(NAME, T)                                                              \
  void NAME(tapa::istream<T> &s, tapa::async_mmap<bus_t> &dst, uint32_t n) {         \
    for (uint32_t i_req = 0, i_rsp = 0; i_rsp < n;) {                                \
      _Pragma("HLS pipeline II = 1") if (i_req < n && !s.empty() &&                  \
                                         !dst.write_addr.full() &&                   \
                                         !dst.write_data.full()) {                   \
        dst.write_addr.write(i_req);                                                 \
        dst.write_data.write((bus_t)s.read());                                       \
        i_req++;                                                                     \
      }                                                                              \
      uint8_t r;                                                                     \
      if (dst.write_resp.try_read(r)) i_rsp += (uint32_t)r + 1;                      \
    }                                                                                \
  }
DK_SRC(SrcCmd, cmd_t)
DK_SRC(SrcReq, mreq_t)
DK_SRC(SrcAw, kvaw_t)
DK_SRC(SrcW, kvw_t)
DK_SRC(SrcTok, wbeat_t)
DK_SRC(SrcVec, pvec_t)
DK_SRC(SrcTap, ptap_t)
DK_SRC(SrcPtok, ptok_t)
DK_SRC(SrcPtin, ptin_t)
DK_SNK(SnkW257, wbeat_t)
DK_SNK(SnkDone, done_t)
DK_SNK(SnkRsp, mrsp_t)
DK_SNK(SnkB, kvb_t)
DK_SNK(SnkAck, kvack_t)
DK_SNK(SnkTok32, tokw_t)

// a vector word (513 bits): data to `dst`, the last bit to `lst`
void SnkVec(tapa::istream<vec_t> &s, tapa::async_mmap<bus_t> &dst,
            tapa::async_mmap<ap_uint<32>> &lst, uint32_t n) {
  for (uint32_t i_req = 0, r0 = 0, r1 = 0; r0 < n || r1 < n;) {
#pragma HLS pipeline II = 1
    if (i_req < n && !s.empty() && !dst.write_addr.full() && !dst.write_data.full() &&
        !lst.write_addr.full() && !lst.write_data.full()) {
      const vec_t v = s.read();
      dst.write_addr.write(i_req);
      dst.write_data.write(v(511, 0));
      lst.write_addr.write(i_req);
      lst.write_data.write((ap_uint<32>)v[512]);
      i_req++;
    }
    uint8_t x;
    if (dst.write_resp.try_read(x)) r0 += (uint32_t)x + 1;
    if (lst.write_resp.try_read(x)) r1 += (uint32_t)x + 1;
  }
}


// The lock (kernel 2026-11-28, the stalled-pipeline hazard): a command source that sends
// the next command only after the current one's done token has come back (each command of
// these tasks, END included, answers exactly one), storing the tokens as SnkDone does. A
// task whose pipeline holds a word until its next input arrives then hangs here, in
// co-simulation, instead of passing because every input was waiting. No loop of it is
// pipelined.
void SrcCmdLock(tapa::mmap<bus_t> src, uint32_t n, tapa::ostream<cmd_t> &cmd,
                tapa::istream<done_t> &done, tapa::mmap<bus_t> dst, uint32_t n_done) {
  for (uint32_t i = 0; i < n; i++) {
#pragma HLS pipeline off
    cmd.write((cmd_t)src[i]);
    // its done token, in a polling loop: a blocking read right after the write was
    // scheduled one state BEFORE it (SrcCmdLock's schedule, ST_10 / ST_11): a deadlock
    done_t d;
    bool got = false;
    while (!got) {
#pragma HLS pipeline off
      got = done.try_read(d);
    }
    dst[i] = (bus_t)d;
  }
}

// The lock for w_rd (no done token): the next STREAM only after the current one's frame
// has come out to its last word.
void SrcCmdLockW(tapa::mmap<bus_t> src, uint32_t n, tapa::ostream<cmd_t> &cmd,
                 tapa::istream<wbeat_t> &wb, tapa::mmap<bus_t> dst, uint32_t n_wb) {
  uint32_t nw = 0;
  for (uint32_t i = 0; i < n; i++) {
#pragma HLS pipeline off
    const bus_t w = src[i];
    cmd.write((cmd_t)w);
    if (w(7, 0) != OP_STREAM) continue;  // END, or an opcode w_rd ignores: no frame
    for (bool more = true; more;) {
#pragma HLS pipeline off
      wbeat_t b;
      if (!wb.try_read(b)) continue;  // polled: never scheduled ahead of the command
      more = !b[256];
      dst[nw++] = (bus_t)b;
    }
  }
}

// The stat client's stand-in on sbb under the order rule: one request (its header and,
// for a write, its data to last) at a time, then its whole response to the status word,
// stored, before the next; the end-of-call request answers nothing.
void StatCliLock(tapa::mmap<bus_t> src, uint32_t n, tapa::ostream<sbw_t> &req,
                 tapa::istream<sbw_t> &rsp, tapa::mmap<bus_t> dst, uint32_t n_rsp) {
  uint32_t nr = 0;
  bool at_hdr = true, eoc = false;
  for (uint32_t i = 0; i < n; i++) {
#pragma HLS pipeline off
    const sbw_t w = (sbw_t)src[i];
    if (at_hdr) eoc = w[49];
    req.write(w);
    at_hdr = w[256];
    if (!w[256] || eoc) continue;
    for (bool more = true; more;) {  // the response, to its status word
#pragma HLS pipeline off
      sbw_t r;
      if (!rsp.try_read(r)) continue;  // polled, as SrcCmdLock's done token
      more = !r[256];
      dst[nr++] = (bus_t)r;
    }
  }
}

#endif
