// C testbench of w_rd (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_w_rd(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<baddr_t> ra;
  hls::stream<beat_t> rd;
  hls::stream<wbeat_t> wb;
  fill<128>(cmd, "cmd");
  fill<256>(rd, "rd");
  w_rd(cmd, ra, rd, wb);
  expect<64>(ra, "ra");
  expect<257>(wb, "wb");
  return g_bad;
}
