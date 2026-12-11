// w_rd: the weight reader of one HBM pseudo-channel (kernel contract 1.2, 2.3 w_rd STREAM,
// 3.6, S10 wb_k; C8, C32). One per weight port; invoked once per kernel call.
#ifndef W_RD_H
#define W_RD_H
#include "mem_words.h"

namespace dkm {  // this study's names (see mem_words.h)

#define OP_STREAM 1
#define W_RD_SPAN (1ull << 32)  // base + beats must stay below 2^32 beats (128 GiB)

// Stage:      w_rd_ok
// Function:   Whether a command is a STREAM w_rd serves: not void, beats (arg1) at least 1
//             and the range [arg0, arg0 + arg1) below 2^32 beats.
// Golden:     model/dk_mem.py::w_rd_job
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: none
static inline bool w_rd_ok(const cmd_s &c) {
  return c.opcode == OP_STREAM && (c.flags & FLAG_VOID) == 0 && c.arg1 >= 1 &&
         (HLS_UINT(33))c.arg0 + (HLS_UINT(33))c.arg1 <= (HLS_UINT(33))W_RD_SPAN;
}

// Stage:      w_rd_stream
// Function:   One STREAM: beat indices arg0 .. arg0 + arg1 - 1 to the read-address
//             channel, one a cycle, as far ahead of the data as the channel takes them
//             (TAPA's async_mmap merges consecutive indices into AXI bursts of up to 32
//             beats, cut at 4 KiB; requests stay outstanding while the data comes back);
//             each returned beat to wb, through a two-entry buffer (skid2_s), with last on
//             the command's final beat. A refused
//             command reads nothing and writes one zero beat with last (contract 3.9: one
//             frame on every output, so the lane group never waits). The loop ends when
//             every address has gone out and every beat come back (a real memory answers
//             no address it was not given; the back-pressure check's does, the study's design log).
// Golden:     model/dk_mem.py::w_rd_job
// Latency:    arg1 cycles plus the memory's round trip, at one beat a cycle when the
//             memory and wb keep up
// Loops:      w_rd_beats: II=1
// Interfaces: read address [stream]: ra;
//             read data [stream]: rd;
//             weights [stream]: wb;
//             command [static]: c
// Parameters: TB_DEFECT
template <class RA, class RD, class WB>
static void w_rd_stream(const cmd_s &c, RA &ra, RD &rd, WB &wb) {
  const bool ok = w_rd_ok(c);
  const len_t n = ok ? c.arg1 : (len_t)1;
  const len_t lastk = (TB_DEFECT == 1) ? (len_t)(n - 2) : (len_t)(n - 1);
  const baddr_t base = c.arg0;
  len_t i_req = 0, i_rsp = 0;
  skid2_s<wbeat_t> k;
  skid_init(k);
w_rd_beats:
  while (i_rsp < n || (ok && i_req < n) || k.occ != 0) {  // every address out, every beat on
    DK_PIPELINE();
    if (ok && i_req < n && NB_WRITE(ra, (uint64_t)(base + i_req))) i_req++;
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(wb, k, occ0);
    bool pushed = false;
    if (i_rsp < n && occ0 != 2 && (!ok || !rd.empty())) {
      wbeat_t w = 0;
      if (ok) w(255, 0) = rd.read();
      w[256] = i_rsp == lastk;  // TB_DEFECT 1: last one beat early (negative control)
      skid_push(k, w);
      pushed = true;
      i_rsp++;
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
}

// Stage:      w_rd_task
// Function:   Commands in order until END (contract C13: one invocation a call; w_rd sends
//             no done token, lin4 RUN covers it); an opcode it does not have is ignored.
// Golden:     model/dk_mem.py::w_rd_job
// Latency:    the sum of its commands
// Loops:      w_rd_cmds: one command a trip
// Interfaces: commands [stream]: cmd;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             weights [stream]: wb
// Parameters: none
template <class CMD, class RA, class RD, class WB>
static void w_rd_task(CMD &cmd, RA &ra, RD &rd, WB &wb) {
w_rd_cmds:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    if (c.opcode == OP_STREAM) w_rd_stream(c, ra, rd, wb);
  }
}
}  // namespace dkm
#endif
