// C testbench of attn_rmux (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_attn_rmux(const std::string &dir) {
  hls::stream<mreq_t> areq, mreq[RMUX_PORTS];
  hls::stream<mrsp_t> arsp, mrsp[RMUX_PORTS];
  hls::stream<done_t> rdone;
  fill<72>(areq, "areq");
  fill<259>(mrsp[0], "mrsp0");
  fill<259>(mrsp[1], "mrsp1");
  attn_rmux(areq, arsp, mreq, mrsp, rdone, (HLS_UINT(32))hls_tb::meta(dir, "eng"),
            (HLS_UINT(32))hls_tb::meta(dir, "kv_bytes"));
  expect<259>(arsp, "arsp");
  expect<72>(mreq[0], "mreq0");
  expect<72>(mreq[1], "mreq1");
  expect<128>(rdone, "rdone", hls_tb::meta(dir, "mask_rdone"));
  return g_bad;
}
