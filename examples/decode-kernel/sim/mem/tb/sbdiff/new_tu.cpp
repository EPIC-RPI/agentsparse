// Differential test of the small-buffer split, adopted from the review (2026-11-28); run.sh builds and runs it.
#include "io.h"
#include "new/sb_mux.h"  // the working tree's arbiter and server (run.sh)
using namespace dkm;
template <int M, class Q>
static void go(const std::vector<W257> req_in[3], const std::vector<ap_uint<256>> &rdv, size_t nwb, Out &o) {
  // pass A: the arbiter's requests (its xreq does not depend on xrsp's contents)
  hls::stream<sbw_t> req[3], rsp[3], xrsp;
  hls::stream<Q> xreq;
  size_t nreq = 0;
  for (int c = 0; c < 3; c++) { for (auto &w : req_in[c]) req[c].write(w); nreq += req_in[c].size(); }
  for (size_t i = 0; i < nreq + 4; i++) xrsp.write(sb_status_word(0, 0));
  sb_arb_task<M, Q>(req, rsp, xreq, xrsp);
  std::vector<Q> xq;
  while (!xreq.empty()) xq.push_back(xreq.read());
  // pass B: the server
  hls::stream<Q> xreq2; hls::stream<sbw_t> xrsp2;
  hls::stream<baddr_t> ra, wa; hls::stream<beat_t> rd, wd; hls::stream<uint8_t> wb;
  for (auto &w : xq) xreq2.write(w);
  for (auto &w : rdv) rd.write(w);
  for (size_t i = 0; i < nwb; i++) wb.write(0);
  sb_srv_task<M, Q>(xreq2, xrsp2, ra, rd, wa, wd, wb);
  if (!xreq2.empty()) fprintf(stderr, "server left %zu xreq words\n", xreq2.size());
  // pass C: the arbiter again, on the server's answers
  hls::stream<sbw_t> req3[3], rsp3[3]; hls::stream<Q> xreq3;
  for (int c = 0; c < 3; c++) for (auto &w : req_in[c]) req3[c].write(w);
  sb_arb_task<M, Q>(req3, rsp3, xreq3, xrsp2);
  if (!xrsp2.empty()) fprintf(stderr, "arbiter left %zu xrsp words\n", xrsp2.size());
  size_t k = 0; bool same = xreq3.size() == xq.size();
  while (!xreq3.empty()) { Q w = xreq3.read(); if (k < xq.size() && w != xq[k]) same = false; k++; }
  if (!same) fprintf(stderr, "arbiter xreq differs between passes\n");
  for (int c = 0; c < 3; c++) { while (!rsp3[c].empty()) o.rsp[c].push_back(rsp3[c].read()); o.left_req[c] = req3[c].size(); }
  while (!ra.empty()) o.ra.push_back(ra.read().to_uint64());
  while (!wa.empty()) o.wa.push_back(wa.read().to_uint64());
  while (!wd.empty()) o.wd.push_back(wd.read());
  o.rd_used = rdv.size() - rd.size(); o.wb_used = nwb - wb.size();
  for (auto &w : xq) { W257 x = 0; x(Q::width - 1, 0) = w; o.xreq.push_back(x); }
}
void run_new(int M, const std::vector<W257> req[3], const std::vector<ap_uint<256>> &rd, size_t nwb, Out &o) {
  if (M == 0) go<0, sbqa_t>(req, rd, nwb, o); else go<1, sbqb_t>(req, rd, nwb, o);
}
