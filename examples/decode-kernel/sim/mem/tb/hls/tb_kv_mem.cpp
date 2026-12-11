// C testbench of kv_mem (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_kv_mem(const std::string &dir) {
  hls::stream<mreq_t> mreq;
  hls::stream<mrsp_t> mrsp;
  hls::stream<kvaw_t> aw;
  hls::stream<kvw_t> w;
  hls::stream<kvb_t> b;
  hls::stream<done_t> mdone;
  hls::stream<baddr_t> ra, wa;
  hls::stream<beat_t> rd, wd;
  hls::stream<wresp_t> wr;
  fill<72>(mreq, "mreq");
  fill<64>(aw, "aw");
  fill<289>(w, "w");
  fill<256>(rd, "rd");
  for (const auto &x : words<8>("wr")) wr.write((wresp_t)x.to_uint64());
  kv_mem(mreq, mrsp, aw, w, b, mdone, ra, rd, wa, wd, wr,
         (HLS_UINT(64))hls_tb::meta(dir, "kv_bytes"));
  expect<259>(mrsp, "mrsp");
  expect<8>(b, "b");
  expect<128>(mdone, "mdone");
  expect<64>(ra, "ra");
  expect<64>(wa, "wa");
  expect<256>(wd, "wd");
  return g_bad;
}
