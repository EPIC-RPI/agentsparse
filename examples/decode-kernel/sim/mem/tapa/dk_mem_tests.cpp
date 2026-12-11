// Test graphs of the memory tasks: each task between sources that replay its golden
// input streams from memory and sinks that store its output streams to memory, with its
// own memory a real tapa::async_mmap on the packed image (TAPA software simulation: a
// host array; co-simulation: TAPA's AXI RAM model, which is not HBM). Stream words are
// stored one per 512-bit element (bits 512 and up, the last bit of S36/S37, in a second
// 32-bit buffer). The sources and sinks are test scaffolding, not kernel tasks.
#include "dk_scaffold.h"

void WrdTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<beat_t> mem,
            tapa::mmap<bus_t> wb_out, uint32_t n_wb) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<wbeat_t, 32> wb("wb");
  tapa::task()
      .invoke(SrcCmdLockW, cmd_in, n_cmd, cmd, wb, wb_out, n_wb)
      .invoke(w_rd, cmd, mem, wb);
}

void KvmemTop(tapa::mmap<bus_t> req_in, uint32_t n_req, tapa::mmap<bus_t> aw_in,
              uint32_t n_aw, tapa::mmap<bus_t> w_in, uint32_t n_w,
              tapa::mmap<beat_t> mem, uint64_t kv_bytes, tapa::mmap<bus_t> rsp_out,
              uint32_t n_rsp, tapa::mmap<bus_t> b_out, uint32_t n_b,
              tapa::mmap<bus_t> mdone_out, uint32_t n_mdone) {
  tapa::stream<mreq_t, 4> mreq("mreq");
  tapa::stream<mrsp_t, 32> mrsp("mrsp");
  tapa::stream<kvaw_t, 4> aw("aw");
  tapa::stream<kvw_t, 4> w("w");
  tapa::stream<kvb_t, 4> b("b");
  tapa::stream<done_t, 8> mdone("mdone");
  tapa::task()
      .invoke(SrcReq, req_in, n_req, mreq)
      .invoke(SrcAw, aw_in, n_aw, aw)
      .invoke(SrcW, w_in, n_w, w)
      .invoke(kv_mem, mreq, mrsp, aw, w, b, mdone, mem, kv_bytes)
      .invoke(SnkRsp, mrsp, rsp_out, n_rsp)
      .invoke(SnkB, b, b_out, n_b)
      .invoke(SnkDone, mdone, mdone_out, n_mdone);
}

// kv_app and kv_mem joined on the port: appends written through kv_mem while the engine's
// reads of the prompt's whole pages are served.
void KvTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<bus_t> tok_in,
           uint32_t n_tok, tapa::mmap<bus_t> req_in, uint32_t n_req,
           tapa::mmap<beat_t> mem, uint64_t kv_bytes, uint64_t kv_bytes_app,
           tapa::mmap<bus_t> done_out, uint32_t n_done, tapa::mmap<bus_t> ack_out, uint32_t n_ack,
           tapa::mmap<bus_t> rsp_out, uint32_t n_rsp, tapa::mmap<bus_t> mdone_out,
           uint32_t n_mdone) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<done_t, 4> done("done");
  tapa::stream<wbeat_t, 8> tok("tok");
  tapa::stream<kvack_t, 4> ack("ack");
  tapa::stream<kvaw_t, 4> aw("aw");
  tapa::stream<kvw_t, 8> w("w");
  tapa::stream<kvb_t, 8> b("b");
  tapa::stream<mreq_t, 4> mreq("mreq");
  tapa::stream<mrsp_t, 32> mrsp("mrsp");
  tapa::stream<done_t, 8> mdone("mdone");
  tapa::task()
      .invoke(SrcCmdLock, cmd_in, n_cmd, cmd, done, done_out, n_done)
      .invoke(SrcTok, tok_in, n_tok, tok)
      .invoke(SrcReq, req_in, n_req, mreq)
      .invoke(kv_app, cmd, done, tok, ack, aw, w, b, kv_bytes_app)
      .invoke(kv_mem, mreq, mrsp, aw, w, b, mdone, mem, kv_bytes)
      .invoke(SnkAck, ack, ack_out, n_ack)
      .invoke(SnkRsp, mrsp, rsp_out, n_rsp)
      .invoke(SnkDone, mdone, mdone_out, n_mdone);
}

void GrdTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<beat_t> mem,
            tapa::mmap<bus_t> done_out, uint32_t n_done, tapa::mmap<bus_t> out_v,
            tapa::mmap<ap_uint<32>> out_l, uint32_t n_out) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<done_t, 4> done("done");
  tapa::stream<vec_t, 8> out("out");
  tapa::task()
      .invoke(SrcCmdLock, cmd_in, n_cmd, cmd, done, done_out, n_done)
      .invoke(g_rd, cmd, done, mem, out)
      .invoke(SnkVec, out, out_v, out_l, n_out);
}

void RrdTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<beat_t> mem,
            tapa::mmap<bus_t> done_out, uint32_t n_done, tapa::mmap<bus_t> out_v,
            tapa::mmap<ap_uint<32>> out_l, uint32_t n_out) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<done_t, 4> done("done");
  tapa::stream<vec_t, 8> out("out");
  tapa::task()
      .invoke(SrcCmdLock, cmd_in, n_cmd, cmd, done, done_out, n_done)
      .invoke(r_rd, cmd, done, mem, out)
      .invoke(SnkVec, out, out_v, out_l, n_out);
}

void ErdTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<beat_t> emb,
            tapa::mmap<tokw_t> tok, tapa::mmap<bus_t> done_out, uint32_t n_done,
            tapa::mmap<bus_t> row_out, uint32_t n_row, tapa::mmap<bus_t> tokin_out,
            uint32_t n_tokin) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<done_t, 4> done("done");
  tapa::stream<wbeat_t, 8> row("row");
  tapa::stream<tokw_t, 4> tokin("tokin");
  tapa::task()
      .invoke(SrcCmdLock, cmd_in, n_cmd, cmd, done, done_out, n_done)
      .invoke(e_rd, cmd, done, row, tokin, emb, tok)
      .invoke(SnkW257, row, row_out, n_row)
      .invoke(SnkTok32, tokin, tokin_out, n_tokin);
}

// the appender side of a port with no appends: its end word only
void AwEnd(tapa::ostream<kvaw_t> &aw) { aw.write((kvaw_t)1 << 40); }
void WNone(tapa::ostream<kvw_t> &w) {}
void BDrop(tapa::istream<kvb_t> &b) {}

// attn_rmux of engine `eng` with a kv_mem on each of its RMUX_PORTS ports
void RmuxTop(tapa::mmap<bus_t> req_in, uint32_t n_req, tapa::mmaps<beat_t, RMUX_PORTS> mems,
             uint32_t kv_bytes, uint64_t kv_bytes64, uint32_t eng, tapa::mmap<bus_t> rsp_out,
             uint32_t n_rsp,
             tapa::mmap<bus_t> rdone_out, uint32_t n_rdone,
             tapa::mmaps<bus_t, RMUX_PORTS> mdone_out, uint32_t n_mdone) {
  tapa::stream<mreq_t, 4> areq("areq");
  tapa::stream<mrsp_t, 32> arsp("arsp");
  tapa::stream<done_t, 4> rdone("rdone");
  tapa::streams<mreq_t, RMUX_PORTS, 4> mreq("mreq");
  tapa::streams<mrsp_t, RMUX_PORTS, 32> mrsp("mrsp");
  tapa::streams<kvaw_t, RMUX_PORTS, 2> aw("aw");
  tapa::streams<kvw_t, RMUX_PORTS, 2> w("w");
  tapa::streams<kvb_t, RMUX_PORTS, 2> b("b");
  tapa::streams<done_t, RMUX_PORTS, 8> mdone("mdone");
  tapa::task()
      .invoke(SrcReq, req_in, n_req, areq)
      .invoke(attn_rmux, areq, arsp, mreq, mrsp, rdone, eng, kv_bytes)
      .invoke<tapa::join, RMUX_PORTS>(AwEnd, aw)
      .invoke<tapa::join, RMUX_PORTS>(WNone, w)
      .invoke<tapa::join, RMUX_PORTS>(kv_mem, mreq, mrsp, aw, w, b, mdone, mems, kv_bytes64)
      .invoke<tapa::join, RMUX_PORTS>(BDrop, b)
      .invoke(SnkRsp, arsp, rsp_out, n_rsp)
      .invoke(SnkDone, rdone, rdone_out, n_rdone)
      .invoke<tapa::join, RMUX_PORTS>(SnkDone, mdone, mdone_out, n_mdone);
}

// p_wr with its dump buffer; the 513-bit S29 words come from two buffers (data, last)
void SrcVecL(tapa::async_mmap<bus_t> &src, tapa::async_mmap<ap_uint<32>> &lst, uint32_t n,
             tapa::ostream<pvec_t> &s) {
  for (uint32_t ia = 0, ib = 0, i_rsp = 0; i_rsp < n;) {
#pragma HLS pipeline II = 1
    if (ia < n && src.read_addr.try_write(ia)) ia++;
    if (ib < n && lst.read_addr.try_write(ib)) ib++;
    if (!src.read_data.empty() && !lst.read_data.empty() && !s.full()) {
      pvec_t v = 0;
      v(511, 0) = src.read_data.read();
      v[512] = lst.read_data.read()[0];
      s.write(v);
      i_rsp++;
    }
  }
}

void PwrTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<bus_t> h_in,
            tapa::mmap<ap_uint<32>> h_last, uint32_t n_h, tapa::mmap<bus_t> tap_in,
            uint32_t n_tap, tapa::mmap<bus_t> q_in, uint32_t n_q, tapa::mmap<bus_t> tok_in,
            uint32_t n_tok, tapa::mmap<bus_t> tin_in, uint32_t n_tin, tapa::mmap<beat_t> dump,
            uint32_t probe, tapa::mmap<bus_t> done_out, uint32_t n_done) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<done_t, 4> done("done");
  tapa::stream<pvec_t, 8> pr_h("pr_h");
  tapa::stream<ptap_t, 8> pr_tap("pr_tap");
  tapa::stream<ptap_t, 8> pr_q("pr_q");
  tapa::stream<ptok_t, 4> pr_tok("pr_tok");
  tapa::stream<ptin_t, 4> pr_tokin("pr_tokin");
  tapa::task()
      .invoke(SrcCmdLock, cmd_in, n_cmd, cmd, done, done_out, n_done)
      .invoke(SrcVecL, h_in, h_last, n_h, pr_h)
      .invoke(SrcTap, tap_in, n_tap, pr_tap)
      .invoke(SrcTap, q_in, n_q, pr_q)
      .invoke(SrcPtok, tok_in, n_tok, pr_tok)
      .invoke(SrcPtin, tin_in, n_tin, pr_tokin)
      .invoke(p_wr, cmd, done, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, dump, probe);
}

void TrdTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<beat_t> mem,
            tapa::mmap<bus_t> done_out, uint32_t n_done, tapa::mmap<bus_t> tab_out,
            uint32_t n_tab) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<done_t, 4> done("done");
  tapa::stream<wbeat_t, 8> tab("tab");
  tapa::task()
      .invoke(SrcCmdLock, cmd_in, n_cmd, cmd, done, done_out, n_done)
      .invoke(t_rd, cmd, done, mem, tab)
      .invoke(SnkW257, tab, tab_out, n_tab);
}

// ---- the small-buffer masters (hw/hls/sb_mux.h)

// sb_rd alone: each client's request words from a buffer (all sent at once; the mux takes
// one whole request at a time), its responses to a buffer.
void SbRdTop(tapa::mmap<bus_t> q0, uint32_t n_q0, tapa::mmap<bus_t> q1, uint32_t n_q1,
             tapa::mmap<bus_t> q2, uint32_t n_q2, tapa::mmap<beat_t> sba,
             tapa::mmap<bus_t> r0, uint32_t n_r0, tapa::mmap<bus_t> r1, uint32_t n_r1,
             tapa::mmap<bus_t> r2, uint32_t n_r2) {
  tapa::streams<sbw_t, SB_CLIENTS, 4> req("req");
  tapa::streams<sbw_t, SB_CLIENTS, 8> rsp("rsp");
  tapa::stream<sbqa_t, 2> xqa("xqa");  // the link: one tagged request stream, one answer stream
  tapa::stream<sbw_t, 2> xrsp("xrsp");
  tapa::task()
      .invoke(SrcTok, q0, n_q0, req)
      .invoke(SrcTok, q1, n_q1, req)
      .invoke(SrcTok, q2, n_q2, req)
      .invoke(sb_arb_rd, req, rsp, xqa, xrsp)
      .invoke(sb_rd, xqa, xrsp, sba)
      .invoke(SnkW257, rsp, r0, n_r0)
      .invoke(SnkW257, rsp, r1, n_r1)
      .invoke(SnkW257, rsp, r2, n_r2);
}

// sb_rw alone, as SbRdTop.
void SbRwTop(tapa::mmap<bus_t> q0, uint32_t n_q0, tapa::mmap<bus_t> q1, uint32_t n_q1,
             tapa::mmap<bus_t> q2, uint32_t n_q2, tapa::mmap<beat_t> sbb,
             tapa::mmap<bus_t> r0, uint32_t n_r0, tapa::mmap<bus_t> r1, uint32_t n_r1,
             tapa::mmap<bus_t> r2, uint32_t n_r2) {
  tapa::streams<sbw_t, SB_CLIENTS, 4> req("req");
  tapa::streams<sbw_t, SB_CLIENTS, 8> rsp("rsp");
  tapa::stream<sbqb_t, 2> xqb("xqb");  // the link: one tagged request stream, one answer stream
  tapa::stream<sbw_t, 2> xrsp("xrsp");
  tapa::task()
      .invoke(SrcTok, q0, n_q0, req)
      .invoke(SrcTok, q1, n_q1, req)
      .invoke(SrcTok, q2, n_q2, req)
      .invoke(sb_arb_rw, req, rsp, xqb, xrsp)
      .invoke(sb_rw, xqb, xrsp, sbb)
      .invoke(SnkW257, rsp, r0, n_r0)
      .invoke(SnkW257, rsp, r1, n_r1)
      .invoke(SnkW257, rsp, r2, n_r2);
}

// sba: e_rd_sb (client 0), g_rd_sb (1), t_rd_sb (2) and sb_rd on one buffer.
void SbaTop(tapa::mmap<bus_t> ce, uint32_t n_ce, tapa::mmap<bus_t> cg, uint32_t n_cg,
            tapa::mmap<bus_t> ct, uint32_t n_ct, tapa::mmap<beat_t> sba,
            tapa::mmap<bus_t> e_done, uint32_t n_ed, tapa::mmap<bus_t> row_out,
            uint32_t n_row, tapa::mmap<bus_t> tokin_out, uint32_t n_tokin,
            tapa::mmap<bus_t> g_done, uint32_t n_gd, tapa::mmap<bus_t> gain_v,
            tapa::mmap<ap_uint<32>> gain_l, uint32_t n_gain, tapa::mmap<bus_t> t_done,
            uint32_t n_td, tapa::mmap<bus_t> tab_out, uint32_t n_tab) {
  tapa::stream<cmd_t, 4> cmd_e("cmd_e");
  tapa::stream<cmd_t, 4> cmd_g("cmd_g");
  tapa::stream<cmd_t, 4> cmd_tr("cmd_tr");
  tapa::stream<done_t, 4> de("de");
  tapa::stream<done_t, 4> dg("dg");
  tapa::stream<done_t, 4> dt("dt");
  tapa::stream<wbeat_t, 8> row("row");
  tapa::stream<wbeat_t, 8> tab("tab");
  tapa::stream<tokw_t, 4> tokin("tokin");
  tapa::stream<vec_t, 8> gain("gain");
  tapa::streams<sbw_t, SB_CLIENTS, 4> req("req");
  tapa::streams<sbw_t, SB_CLIENTS, SBA_RSP_DEPTH> rsp("rsp");  // contract 3.10's depths
  tapa::stream<sbqa_t, 2> xqa("xqa");  // the link: one tagged request stream, one answer stream
  tapa::stream<sbw_t, 2> xrsp("xrsp");
  tapa::task()
      .invoke(SrcCmdLock, ce, n_ce, cmd_e, de, e_done, n_ed)
      .invoke(SrcCmdLock, cg, n_cg, cmd_g, dg, g_done, n_gd)
      .invoke(SrcCmdLock, ct, n_ct, cmd_tr, dt, t_done, n_td)
      .invoke(e_rd_sb, cmd_e, de, row, tokin, req, rsp)
      .invoke(g_rd_sb, cmd_g, dg, req, rsp, gain)
      .invoke(t_rd_sb, cmd_tr, dt, req, rsp, tab)
      .invoke(sb_arb_rd, req, rsp, xqa, xrsp)
      .invoke(sb_rd, xqa, xrsp, sba)
      .invoke(SnkW257, row, row_out, n_row)
      .invoke(SnkTok32, tokin, tokin_out, n_tokin)
      .invoke(SnkVec, gain, gain_v, gain_l, n_gain)
      .invoke(SnkW257, tab, tab_out, n_tab);
}

// sbb: r_rd_sb (client 0), p_wr_sb (1), a stat stand-in (2: request words from a buffer,
// its responses to one) and sb_rw on one buffer.
void SbbTop(tapa::mmap<bus_t> cr, uint32_t n_cr, tapa::mmap<bus_t> cp, uint32_t n_cp,
            tapa::mmap<bus_t> h_in, tapa::mmap<ap_uint<32>> h_last, uint32_t n_h,
            tapa::mmap<bus_t> tap_in, uint32_t n_tap, tapa::mmap<bus_t> q_in, uint32_t n_q,
            tapa::mmap<bus_t> tok_in, uint32_t n_tok, tapa::mmap<bus_t> tin_in,
            uint32_t n_tin, tapa::mmap<bus_t> q2, uint32_t n_q2, tapa::mmap<beat_t> sbb,
            uint32_t probe, tapa::mmap<bus_t> r_done, uint32_t n_rd, tapa::mmap<bus_t> rope_v,
            tapa::mmap<ap_uint<32>> rope_l, uint32_t n_rope, tapa::mmap<bus_t> p_done,
            uint32_t n_pd, tapa::mmap<bus_t> r2, uint32_t n_r2) {
  tapa::stream<cmd_t, 4> cmd_r("cmd_r");
  tapa::stream<cmd_t, 4> cmd_p("cmd_p");
  tapa::stream<done_t, 4> dr("dr");
  tapa::stream<done_t, 4> dp("dp");
  tapa::stream<vec_t, 8> rope("rope");
  tapa::stream<pvec_t, 8> pr_h("pr_h");
  tapa::stream<ptap_t, 8> pr_tap("pr_tap");
  tapa::stream<ptap_t, 8> pr_q("pr_q");
  tapa::stream<ptok_t, 4> pr_tok("pr_tok");
  tapa::stream<ptin_t, 4> pr_tokin("pr_tokin");
  tapa::streams<sbw_t, SB_CLIENTS, 4> req("req");
  tapa::streams<sbw_t, SB_CLIENTS, SBB_RSP_DEPTH> rsp("rsp");  // contract 3.10's depths
  tapa::stream<sbqb_t, 2> xqb("xqb");  // the link: one tagged request stream, one answer stream
  tapa::stream<sbw_t, 2> xrsp("xrsp");
  tapa::task()
      .invoke(SrcCmdLock, cr, n_cr, cmd_r, dr, r_done, n_rd)
      .invoke(SrcCmdLock, cp, n_cp, cmd_p, dp, p_done, n_pd)
      .invoke(SrcVecL, h_in, h_last, n_h, pr_h)
      .invoke(SrcTap, tap_in, n_tap, pr_tap)
      .invoke(SrcTap, q_in, n_q, pr_q)
      .invoke(SrcPtok, tok_in, n_tok, pr_tok)
      .invoke(SrcPtin, tin_in, n_tin, pr_tokin)
      .invoke(r_rd_sb, cmd_r, dr, req, rsp, rope)
      .invoke(p_wr_sb, cmd_p, dp, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, req, rsp, probe)
      .invoke(StatCliLock, q2, n_q2, req, rsp, r2, n_r2)
      .invoke(sb_arb_rw, req, rsp, xqb, xrsp)
      .invoke(sb_rw, xqb, xrsp, sbb)
      .invoke(SnkVec, rope, rope_v, rope_l, n_rope);
}

// The order rule's deadlock (contract 3.10): t_rd's response is answered first while its
// consumer waits on g_rd's row. GateGT stands for that consumer (d_qkv reads S40 and the
// norm its gain): it takes t_rd's first entry, only then sends g_rd its ROW command, reads
// the whole gain row, then the rest of the entries. With response streams of the depth
// 3.10 requires the master takes t_rd's response whole and serves g_rd; with depth 2 it
// waits on t_rd, whose output waits on the gate, which waits on g_rd: a deadlock (the
// test host's watchdog names the stuck streams).
void GateGT(tapa::istream<wbeat_t> &tab, tapa::istream<vec_t> &gain, tapa::ostream<cmd_t> &gcmd,
            tapa::ostream<wbeat_t> &tab_o, tapa::ostream<vec_t> &gain_o) {
  wbeat_t t;
  while (!tab.try_read(t)) {  // a loop: the ROW command cannot be scheduled ahead of it
#pragma HLS pipeline off
  }
  tab_o.write(t);
  cmd_t c = 0;
  c(7, 0) = 1;                      // ROW, row 0, count D_MODEL
  c(127, 96) = D_MODEL;
  gcmd.write(c);
  gcmd.write((cmd_t)OP_END);
  for (bool more = true; more;) {
    const vec_t v = gain.read();
    gain_o.write(v);
    more = !v[VEC_W];
  }
  for (bool more = !t[256]; more;) {
    t = tab.read();
    tab_o.write(t);
    more = !t[256];
  }
}

// e_rd ends at once in the gate graph (END only): its row and tokin streams carry nothing
void DropW257(tapa::istream<wbeat_t> &s) {}
void DropTok(tapa::istream<tokw_t> &s) {}

#define DK_GATE_TOP(NAME, DEPTH)                                                           \
  void NAME(tapa::mmap<bus_t> ce, uint32_t n_ce, tapa::mmap<bus_t> ct, uint32_t n_ct,        \
            tapa::mmap<beat_t> sba, tapa::mmap<bus_t> e_done, uint32_t n_ed,                 \
            tapa::mmap<bus_t> g_done, uint32_t n_gd, tapa::mmap<bus_t> gain_v,               \
            tapa::mmap<ap_uint<32>> gain_l, uint32_t n_gain, tapa::mmap<bus_t> t_done,       \
            uint32_t n_td, tapa::mmap<bus_t> tab_out, uint32_t n_tab) {                      \
    tapa::stream<cmd_t, 4> cmd_e("cmd_e");                                                   \
    tapa::stream<cmd_t, 4> cmd_g("cmd_g");                                                   \
    tapa::stream<cmd_t, 4> cmd_tr("cmd_tr");                                                 \
    tapa::stream<done_t, 4> de("de");                                                        \
    tapa::stream<done_t, 4> dg("dg");                                                        \
    tapa::stream<done_t, 4> dt("dt");                                                        \
    tapa::stream<wbeat_t, 8> row("row");                                                     \
    tapa::stream<tokw_t, 4> tokin("tokin");                                                  \
    tapa::stream<vec_t, 8> gain("gain");                                                     \
    tapa::stream<vec_t, 8> gain_g("gain_g");                                                 \
    tapa::stream<wbeat_t, 8> tab("tab");                                                     \
    tapa::stream<wbeat_t, 8> tab_g("tab_g");                                                 \
    tapa::streams<sbw_t, SB_CLIENTS, 4> req("req");                                          \
    tapa::streams<sbw_t, SB_CLIENTS, DEPTH> rsp("rsp");                                      \
    tapa::stream<sbqa_t, 2> xqa("xqa");                                                     \
    tapa::stream<sbw_t, 2> xrsp("xrsp");                                                    \
    tapa::task()                                                                             \
        .invoke(SrcCmdLock, ce, n_ce, cmd_e, de, e_done, n_ed)                               \
        .invoke(SrcCmdLock, ct, n_ct, cmd_tr, dt, t_done, n_td)                              \
        .invoke(e_rd_sb, cmd_e, de, row, tokin, req, rsp)                                    \
        .invoke(g_rd_sb, cmd_g, dg, req, rsp, gain)                                          \
        .invoke(t_rd_sb, cmd_tr, dt, req, rsp, tab)                                          \
        .invoke(sb_arb_rd, req, rsp, xqa, xrsp)                                              \
        .invoke(sb_rd, xqa, xrsp, sba)                                                       \
        .invoke(GateGT, tab, gain, cmd_g, tab_g, gain_g)                                     \
        .invoke(DropW257, row)                                                               \
        .invoke(DropTok, tokin)                                                              \
        .invoke(SnkDone, dg, g_done, n_gd)                                                   \
        .invoke(SnkVec, gain_g, gain_v, gain_l, n_gain)                                      \
        .invoke(SnkW257, tab_g, tab_out, n_tab);                                             \
  }
DK_GATE_TOP(SbaGateTop, SBA_RSP_DEPTH)
DK_GATE_TOP(SbaGateShallowTop, 2)

// The write race (kernel 2026-11-28): p_wr_sb's frame depends on a read through the same
// master. TapRace, the frame's producer, emits the first 12 words of the tap frame (more
// than pr_tap's 8, so p_wr has taken its command), only then sends r_rd its ROW command,
// waits for the whole rope row, and emits the rest. A write header sent before the frame
// is held (TB_DEFECT 11) makes sb_rw wait on the write's data, which waits on r_rd's row,
// which waits on sb_rw: a deadlock. p_wr_sb holds the frame first, and the graph finishes.
void TapRace(tapa::mmap<bus_t> src, uint32_t n, tapa::ostream<ptap_t> &tap,
             tapa::ostream<cmd_t> &rcmd, tapa::istream<vec_t> &rope, tapa::mmap<bus_t> rope_v,
             tapa::mmap<ap_uint<32>> rope_l, uint32_t n_rope) {
  for (uint32_t i = 0; i < 12 && i < n; i++) {
#pragma HLS pipeline off
    tap.write((ptap_t)src[i]);
  }
  cmd_t c = 0;
  c(7, 0) = 1;  // ROW, step 3, count HEAD_DIM
  c(63, 32) = 3;
  c(127, 96) = HEAD_DIM;
  rcmd.write(c);
  rcmd.write((cmd_t)OP_END);
  uint32_t k = 0;
  for (bool more = true; more;) {  // polled: never ahead of the command above
#pragma HLS pipeline off
    vec_t v;
    if (!rope.try_read(v)) continue;
    more = !v[VEC_W];
    rope_v[k] = v(511, 0);
    rope_l[k] = v[VEC_W];
    k++;
  }
  for (uint32_t i = 12; i < n; i++) {
#pragma HLS pipeline off
    tap.write((ptap_t)src[i]);
  }
}
void NoVec(tapa::ostream<pvec_t> &s) {}
void NoTap(tapa::ostream<ptap_t> &s) {}
void NoPtok(tapa::ostream<ptok_t> &s) {}
void NoPtin(tapa::ostream<ptin_t> &s) {}

void SbbRaceTop(tapa::mmap<bus_t> cp, uint32_t n_cp, tapa::mmap<bus_t> tap_in, uint32_t n_tap,
                tapa::mmap<bus_t> q2, uint32_t n_q2, tapa::mmap<beat_t> sbb, uint32_t probe,
                tapa::mmap<bus_t> r_done, uint32_t n_rd, tapa::mmap<bus_t> rope_v,
                tapa::mmap<ap_uint<32>> rope_l, uint32_t n_rope, tapa::mmap<bus_t> p_done,
                uint32_t n_pd, tapa::mmap<bus_t> r2, uint32_t n_r2) {
  tapa::stream<cmd_t, 4> cmd_r("cmd_r");
  tapa::stream<cmd_t, 4> cmd_p("cmd_p");
  tapa::stream<done_t, 4> dr("dr");
  tapa::stream<done_t, 4> dp("dp");
  tapa::stream<vec_t, 8> rope("rope");
  tapa::stream<pvec_t, 8> pr_h("pr_h");
  tapa::stream<ptap_t, 8> pr_tap("pr_tap");
  tapa::stream<ptap_t, 8> pr_q("pr_q");
  tapa::stream<ptok_t, 4> pr_tok("pr_tok");
  tapa::stream<ptin_t, 4> pr_tokin("pr_tokin");
  tapa::streams<sbw_t, SB_CLIENTS, 4> req("req");
  tapa::streams<sbw_t, SB_CLIENTS, SBB_RSP_DEPTH> rsp("rsp");
  tapa::stream<sbqb_t, 2> xqb("xqb");  // the link: one tagged request stream, one answer stream
  tapa::stream<sbw_t, 2> xrsp("xrsp");
  tapa::task()
      .invoke(SrcCmdLock, cp, n_cp, cmd_p, dp, p_done, n_pd)
      .invoke(TapRace, tap_in, n_tap, pr_tap, cmd_r, rope, rope_v, rope_l, n_rope)
      .invoke(NoVec, pr_h)
      .invoke(NoTap, pr_q)
      .invoke(NoPtok, pr_tok)
      .invoke(NoPtin, pr_tokin)
      .invoke(r_rd_sb, cmd_r, dr, req, rsp, rope)
      .invoke(p_wr_sb, cmd_p, dp, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, req, rsp, probe)
      .invoke(StatCliLock, q2, n_q2, req, rsp, r2, n_r2)
      .invoke(sb_arb_rw, req, rsp, xqb, xrsp)
      .invoke(sb_rw, xqb, xrsp, sbb)
      .invoke(SnkDone, dr, r_done, n_rd);
}
