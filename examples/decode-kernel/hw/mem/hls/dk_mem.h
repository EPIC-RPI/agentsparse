// Top-level prototypes of the memory tasks as Vitis HLS tops (hw/hls/<task>.cpp), shared
// with the C testbench. Every argument is an ap_fifo stream (a memory channel included:
// beat indices out, beats in, as a TAPA async_mmap's channels), one invocation per kernel
// call (ap_ctrl_hs, contract C13). The same cores run as TAPA tasks (tapa/dk_mem_tasks.h).
#ifndef DK_MEM_H
#define DK_MEM_H
#include "attn_rmux.h"
#include "e_rd.h"
#include "kv_app.h"
#include "kv_mem.h"
#include "p_wr.h"
#include "row_rd.h"
#include "sb_mux.h"
#include "t_rd.h"
#include "w_rd.h"

using namespace dkm;  // the Vitis tops of this study only (TAPA: tapa/dk_mem_tasks.h)

void w_rd(hls::stream<cmd_t> &cmd, hls::stream<baddr_t> &mem_ra, hls::stream<beat_t> &mem_rd,
          hls::stream<wbeat_t> &wb);
void kv_mem(hls::stream<mreq_t> &mreq, hls::stream<mrsp_t> &mrsp, hls::stream<kvaw_t> &aw,
            hls::stream<kvw_t> &w, hls::stream<kvb_t> &b, hls::stream<done_t> &mdone,
            hls::stream<baddr_t> &mem_ra, hls::stream<beat_t> &mem_rd,
            hls::stream<baddr_t> &mem_wa, hls::stream<beat_t> &mem_wd,
            hls::stream<wresp_t> &mem_wr, HLS_UINT(64) kv_bytes);
void kv_app(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<wbeat_t> &tok,
            hls::stream<kvack_t> &ack, hls::stream<kvaw_t> &aw, hls::stream<kvw_t> &w,
            hls::stream<kvb_t> &b, HLS_UINT(64) kv_bytes);
void g_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<baddr_t> &mem_ra,
          hls::stream<beat_t> &mem_rd, hls::stream<vec_t> &gain);
void r_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<baddr_t> &mem_ra,
          hls::stream<beat_t> &mem_rd, hls::stream<vec_t> &rope);
void e_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<wbeat_t> &row,
          hls::stream<tokw_t> &tokin, hls::stream<baddr_t> &emb_ra, hls::stream<beat_t> &emb_rd,
          hls::stream<baddr_t> &tok_ra, hls::stream<tokw_t> &tok_rd);
void attn_rmux(hls::stream<mreq_t> &areq, hls::stream<mrsp_t> &arsp,
               hls::stream<mreq_t> mreq[RMUX_PORTS], hls::stream<mrsp_t> mrsp[RMUX_PORTS],
               hls::stream<done_t> &rdone, HLS_UINT(32) eng, HLS_UINT(32) kv_bytes);
void p_wr(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<pvec_t> &pr_h,
          hls::stream<ptap_t> &pr_tap, hls::stream<ptap_t> &pr_q, hls::stream<ptok_t> &pr_tok,
          hls::stream<ptin_t> &pr_tokin, hls::stream<baddr_t> &dump_wa,
          hls::stream<beat_t> &dump_wd, hls::stream<wresp_t> &dump_wr, HLS_UINT(32) probe);
void t_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<baddr_t> &mem_ra,
          hls::stream<beat_t> &mem_rd, hls::stream<wbeat_t> &tab);
void sb_arb_rd(hls::stream<sbw_t> req[SB_CLIENTS], hls::stream<sbw_t> rsp[SB_CLIENTS],
               hls::stream<sbqa_t> &xreq, hls::stream<sbw_t> &xrsp);
void sb_rd(hls::stream<sbqa_t> &xreq, hls::stream<sbw_t> &xrsp, hls::stream<baddr_t> &mem_ra,
           hls::stream<beat_t> &mem_rd);
void sb_arb_rw(hls::stream<sbw_t> req[SB_CLIENTS], hls::stream<sbw_t> rsp[SB_CLIENTS],
               hls::stream<sbqb_t> &xreq, hls::stream<sbw_t> &xrsp);
void sb_rw(hls::stream<sbqb_t> &xreq, hls::stream<sbw_t> &xrsp, hls::stream<baddr_t> &mem_ra,
           hls::stream<beat_t> &mem_rd, hls::stream<baddr_t> &mem_wa,
           hls::stream<beat_t> &mem_wd, hls::stream<wresp_t> &mem_wr);
#endif
