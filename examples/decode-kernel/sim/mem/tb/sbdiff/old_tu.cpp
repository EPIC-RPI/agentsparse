// Differential test of the small-buffer split, adopted from the review (2026-11-28); run.sh builds and runs it.
#include "io.h"
#define dkm dkm_old
#include "old/sb_mux.h"  // the old core, from git at bd73f10 (run.sh)
using namespace dkm_old;
template <int M>
static void go(const std::vector<W257> req_in[3], const std::vector<ap_uint<256>> &rdv, size_t nwb, Out &o) {
  hls::stream<sbw_t> req[3], rsp[3];
  hls::stream<baddr_t> ra, wa; hls::stream<beat_t> rd, wd; hls::stream<uint8_t> wb;
  for (int c = 0; c < 3; c++) for (auto &w : req_in[c]) req[c].write(w);
  for (auto &w : rdv) rd.write(w);
  for (size_t i = 0; i < nwb; i++) wb.write(0);
  sb_mux_task<M>(req, rsp, ra, rd, wa, wd, wb);
  for (int c = 0; c < 3; c++) { while (!rsp[c].empty()) o.rsp[c].push_back(rsp[c].read()); o.left_req[c] = req[c].size(); }
  while (!ra.empty()) o.ra.push_back(ra.read().to_uint64());
  while (!wa.empty()) o.wa.push_back(wa.read().to_uint64());
  while (!wd.empty()) o.wd.push_back(wd.read());
  o.rd_used = rdv.size() - rd.size(); o.wb_used = nwb - wb.size();
}
void run_old(int M, const std::vector<W257> req[3], const std::vector<ap_uint<256>> &rd, size_t nwb, Out &o) {
  if (M == 0) go<0>(req, rd, nwb, o); else go<1>(req, rd, nwb, o);
}
