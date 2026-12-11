// C testbench of e_rd (G3): one golden case of model/gen_vectors.py through the Vitis
// top, every output stream against the golden words (tb_mem.h); run by tb_main.cpp.
#include "tb_mem.h"

int tb_e_rd(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<wbeat_t> row;
  hls::stream<tokw_t> tokin, td;
  hls::stream<baddr_t> ra, ta;
  hls::stream<beat_t> rd;
  fill<128>(cmd, "cmd");
  fill<256>(rd, "rd");
  fill<32>(td, "td");
  e_rd(cmd, done, row, tokin, ra, rd, ta, td);
  expect<128>(done, "done");
  expect<257>(row, "row");
  expect<32>(tokin, "tokin");
  expect<64>(ra, "ra");
  expect<64>(ta, "ta");
  return g_bad;
}
