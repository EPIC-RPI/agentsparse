// C testbench of p_wr (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_p_wr(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<pvec_t> pr_h;
  hls::stream<ptap_t> pr_tap, pr_q;
  hls::stream<ptok_t> pr_tok;
  hls::stream<ptin_t> pr_tokin;
  hls::stream<baddr_t> wa;
  hls::stream<beat_t> wd;
  hls::stream<wresp_t> wr;
  fill<128>(cmd, "cmd");
  fill<513>(pr_h, "pr_h");
  fill<257>(pr_tap, "pr_tap");
  fill<257>(pr_q, "pr_q");
  fill<256>(pr_tok, "pr_tok");
  fill<32>(pr_tokin, "pr_tokin");
  for (const auto &x : words<8>("wr")) wr.write((wresp_t)x.to_uint64());
  p_wr(cmd, done, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, wa, wd, wr,
       (HLS_UINT(32))hls_tb::meta(dir, "probe"));
  expect<128>(done, "done");
  expect<64>(wa, "wa");
  expect<256>(wd, "wd");
  return g_bad;
}
