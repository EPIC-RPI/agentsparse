// The memory tasks as TAPA tasks: each a one-line body that calls its portable core
// (hw/hls/<task>.h) on TAPA's streams and on the five channels of its tapa::async_mmap
// (read_addr, read_data, write_addr, write_data, write_resp). TAPA compiles each task with
// Vitis HLS into a module whose memory channels are FIFO ports (`<mem>_read_addr_s_din`,
// ...); the top's async_mmap module turns them into one AXI4 master that merges
// consecutive beat indices into bursts of up to 32 beats, cut at 4 KiB (TAPA 0.1.20250815,
// detect_burst.v). Word layouts: kernel contract 3.2; hw/hls/mem_words.h.
#ifndef DK_MEM_TASKS_H
#define DK_MEM_TASKS_H
#include <cstdint>

#include <ap_int.h>
#include <tapa.h>

#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL() _Pragma("HLS unroll")
#define NB_READ(s, v) (s).try_read(v)
#define NB_WRITE(s, v) (s).try_write(v)
#include "attn_rmux.h"
#include "e_rd.h"
#include "kv_app.h"
#include "kv_mem.h"
#include "p_wr.h"
#include "row_rd.h"
#include "sb_client.h"
#include "sb_mux.h"
#include "t_rd.h"
#include "w_rd.h"

// w_rd[k]: weight port k (HBM[k]); commands S1, weights S10.
void w_rd(tapa::istream<dkm::cmd_t> &cmd, tapa::async_mmap<dkm::beat_t> &mem,
          tapa::ostream<dkm::wbeat_t> &wb) {
  dkm::w_rd_task(cmd, mem.read_addr, mem.read_data, wb);
}

// kv_mem[j]: K/V port j (HBM[P + j]); reads S25/S26, writes S19-S21, counters S35.
void kv_mem(tapa::istream<dkm::mreq_t> &mreq, tapa::ostream<dkm::mrsp_t> &mrsp,
            tapa::istream<dkm::kvaw_t> &aw, tapa::istream<dkm::kvw_t> &w, tapa::ostream<dkm::kvb_t> &b,
            tapa::ostream<dkm::done_t> &mdone, tapa::async_mmap<dkm::beat_t> &mem, uint64_t kv_bytes) {
  dkm::kv_mem_task(mreq, mrsp, aw, w, b, mdone, mem.read_addr, mem.read_data, mem.write_addr,
              mem.write_data, mem.write_resp, kv_bytes);
}

// attn_rmux[e]: engine e's requests (S23) to its ports (S25), responses back in order
// (S26 -> S24), counters S34.
void attn_rmux(tapa::istream<dkm::mreq_t> &areq, tapa::ostream<dkm::mrsp_t> &arsp,
               tapa::ostreams<dkm::mreq_t, RMUX_PORTS> &mreq,
               tapa::istreams<dkm::mrsp_t, RMUX_PORTS> &mrsp, tapa::ostream<dkm::done_t> &rdone,
               uint32_t eng, uint32_t kv_bytes) {
  dkm::rmux_task(areq, arsp, mreq, mrsp, rdone, eng, kv_bytes);
}

// kv_app[j]: the appender of KV head j; commands S1, done S2, frames S17, acks S18;
// kv_bytes: the port buffer's bytes (an append whose page passes it is refused, status 5).
void kv_app(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
            tapa::istream<dkm::wbeat_t> &tok, tapa::ostream<dkm::kvack_t> &ack,
            tapa::ostream<dkm::kvaw_t> &aw, tapa::ostream<dkm::kvw_t> &w, tapa::istream<dkm::kvb_t> &b,
            uint64_t kv_bytes) {
  dkm::kv_app_task(cmd, done, tok, ack, aw, w, b, kv_bytes);
}

// g_rd: the norm-gain rows (gains, DDR[0]) on S36.
void g_rd(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
          tapa::async_mmap<dkm::beat_t> &mem, tapa::ostream<dkm::vec_t> &gain) {
  dkm::row_rd_task(cmd, done, mem.read_addr, mem.read_data, gain, UNIT_G_RD, D_MODEL, false,
              GAIN_ROWS);
}

// r_rd: the rotary-table rows (rope, DDR[0]) on S37.
void r_rd(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
          tapa::async_mmap<dkm::beat_t> &mem, tapa::ostream<dkm::vec_t> &rope) {
  dkm::row_rd_task(cmd, done, mem.read_addr, mem.read_data, rope, UNIT_R_RD, HEAD_DIM, true, 0);
}

// t_rd: layer l's kvtab entries (kvtab, DDR[0]) for d_qkv's BUILD.
void t_rd(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
          tapa::async_mmap<dkm::beat_t> &mem, tapa::ostream<dkm::wbeat_t> &tab) {
  dkm::t_rd_task(cmd, done, mem.read_addr, mem.read_data, tab);
}

// e_rd: the embedding rows (emb, DDR[0]) and forced tokens (tokin, DDR[0]).
void e_rd(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
          tapa::ostream<dkm::wbeat_t> &row, tapa::ostream<dkm::tokw_t> &tokin,
          tapa::async_mmap<dkm::beat_t> &emb, tapa::async_mmap<dkm::tokw_t> &tok) {
  dkm::e_rd_task(cmd, done, row, tokin, emb.read_addr, emb.read_data, tok.read_addr,
            tok.read_data);
}

// p_wr: the probe and token dump (dump, DDR[1]); probe frames S29-S33.
void p_wr(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
          tapa::istream<dkm::pvec_t> &pr_h, tapa::istream<dkm::ptap_t> &pr_tap,
          tapa::istream<dkm::ptap_t> &pr_q, tapa::istream<dkm::ptok_t> &pr_tok,
          tapa::istream<dkm::ptin_t> &pr_tokin, tapa::async_mmap<dkm::beat_t> &dump, uint32_t probe) {
  dkm::p_wr_task(cmd, done, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, dump.write_addr, dump.write_data,
            dump.write_resp, probe);
}
// ---- The small-buffer forms (kernel 2026-11-28: no DDR master, at most 33 HBM masters a
// kernel). The masters sb_rd and sb_rw each serve three clients over a request / response
// pair (S41-S44, hw/hls/sb_mux.h), each through its arbiter sb_arb_rd / sb_arb_rw; the client forms below replace their task's own master by
// that pair and keep every other port. The per-task-master forms above stay (the toys).

// Each master is an arbiter (with the clients) and a server (with the AXI master), joined by
// one tagged request stream and one answer stream (2026-11-28, the die crossing; sb_mux.h):
// sba: xreq ap_uint<52>, sbb: xreq ap_uint<257> (header, then a write's data); xrsp 257 both.
// The server keeps the master's name and unit id; the arbiter is a task of its own.

// sb_arb_rd: sba's arbiter; clients 0 e_rd_sb, 1 g_rd_sb, 2 t_rd_sb (S41 req, S42 rsp).
void sb_arb_rd(tapa::istreams<dkm::sbw_t, SB_CLIENTS> &req, tapa::ostreams<dkm::sbw_t, SB_CLIENTS> &rsp,
               tapa::ostream<dkm::sbqa_t> &xreq, tapa::istream<dkm::sbw_t> &xrsp) {
  dkm::sb_arb_task<0, dkm::sbqa_t>(req, rsp, xreq, xrsp);
}
// sb_rd (unit 23): sba's server, its master.
void sb_rd(tapa::istream<dkm::sbqa_t> &xreq, tapa::ostream<dkm::sbw_t> &xrsp,
           tapa::async_mmap<dkm::beat_t> &sba) {
  dkm::sb_srv_task<0, dkm::sbqa_t>(xreq, xrsp, sba.read_addr, sba.read_data, sba.write_addr,
                                   sba.write_data, sba.write_resp);
}
// sb_arb_rw: sbb's arbiter; clients 0 r_rd_sb, 1 p_wr_sb, 2 dk_seq's stat (S43, S44).
void sb_arb_rw(tapa::istreams<dkm::sbw_t, SB_CLIENTS> &req, tapa::ostreams<dkm::sbw_t, SB_CLIENTS> &rsp,
               tapa::ostream<dkm::sbqb_t> &xreq, tapa::istream<dkm::sbw_t> &xrsp) {
  dkm::sb_arb_task<1, dkm::sbqb_t>(req, rsp, xreq, xrsp);
}
// sb_rw (unit 24): sbb's server, its master.
void sb_rw(tapa::istream<dkm::sbqb_t> &xreq, tapa::ostream<dkm::sbw_t> &xrsp,
           tapa::async_mmap<dkm::beat_t> &sbb) {
  dkm::sb_srv_task<1, dkm::sbqb_t>(xreq, xrsp, sbb.read_addr, sbb.read_data, sbb.write_addr,
                                   sbb.write_data, sbb.write_resp);
}
// e_rd over sba (client 0): S39 rows, S33 tokens fed.
void e_rd_sb(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
             tapa::ostream<dkm::wbeat_t> &row, tapa::ostream<dkm::tokw_t> &tokin,
             tapa::ostream<dkm::sbw_t> &req, tapa::istream<dkm::sbw_t> &rsp) {
  dkm::e_rd_task_sb(cmd, done, row, tokin, req, rsp);
}
// g_rd over sba (client 1): S36 gain rows.
void g_rd_sb(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
             tapa::ostream<dkm::sbw_t> &req, tapa::istream<dkm::sbw_t> &rsp,
             tapa::ostream<dkm::vec_t> &gain) {
  dkm::row_rd_task_sb(cmd, done, req, rsp, gain, UNIT_G_RD, D_MODEL, false, GAIN_ROWS,
                      SBA_GAIN_BASE);
}
// t_rd over sba (client 2): S40 kvtab entries.
void t_rd_sb(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
             tapa::ostream<dkm::sbw_t> &req, tapa::istream<dkm::sbw_t> &rsp,
             tapa::ostream<dkm::wbeat_t> &tab) {
  dkm::t_rd_task_sb(cmd, done, req, rsp, tab);
}
// r_rd over sbb (client 0): S37 rope rows.
void r_rd_sb(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
             tapa::ostream<dkm::sbw_t> &req, tapa::istream<dkm::sbw_t> &rsp,
             tapa::ostream<dkm::vec_t> &rope) {
  dkm::row_rd_task_sb(cmd, done, req, rsp, rope, UNIT_R_RD, HEAD_DIM, true, 0, SBB_ROPE_BASE);
}
// p_wr over sbb (client 1): the dump records; probe frames S29-S33.
void p_wr_sb(tapa::istream<dkm::cmd_t> &cmd, tapa::ostream<dkm::done_t> &done,
             tapa::istream<dkm::pvec_t> &pr_h, tapa::istream<dkm::ptap_t> &pr_tap,
             tapa::istream<dkm::ptap_t> &pr_q, tapa::istream<dkm::ptok_t> &pr_tok,
             tapa::istream<dkm::ptin_t> &pr_tokin, tapa::ostream<dkm::sbw_t> &req,
             tapa::istream<dkm::sbw_t> &rsp, uint32_t probe) {
  dkm::p_wr_task_sb(cmd, done, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, req, rsp, probe);
}
#endif
