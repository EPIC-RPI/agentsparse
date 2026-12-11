// C testbench of t_rd (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_t_rd(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<baddr_t> ra;
  hls::stream<beat_t> rd;
  hls::stream<wbeat_t> tab;
  fill<128>(cmd, "cmd");
  fill<256>(rd, "rd");
  t_rd(cmd, done, ra, rd, tab);
  expect<128>(done, "done");
  expect<64>(ra, "ra");
  expect<257>(tab, "tab");
  return g_bad;
}
