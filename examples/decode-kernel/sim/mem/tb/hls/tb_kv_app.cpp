// C testbench of kv_app (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_kv_app(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<wbeat_t> tok;
  hls::stream<kvack_t> ack;
  hls::stream<kvaw_t> aw;
  hls::stream<kvw_t> w;
  hls::stream<kvb_t> b;
  fill<128>(cmd, "cmd");
  fill<257>(tok, "tok");
  fill<8>(b, "b");
  kv_app(cmd, done, tok, ack, aw, w, b, (HLS_UINT(64))hls_tb::meta(dir, "kv_bytes"));
  expect<128>(done, "done");
  expect<32>(ack, "ack");
  expect<64>(aw, "aw");
  expect<289>(w, "w");
  return g_bad;
}
