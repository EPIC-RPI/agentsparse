// C testbench of r_rd (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_r_rd(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<baddr_t> ra;
  hls::stream<beat_t> rd;
  hls::stream<vec_t> out;
  fill<128>(cmd, "cmd");
  fill<256>(rd, "rd");
  r_rd(cmd, done, ra, rd, out);
  expect<128>(done, "done");
  expect<64>(ra, "ra");
  expect<513>(out, "out");
  return g_bad;
}
