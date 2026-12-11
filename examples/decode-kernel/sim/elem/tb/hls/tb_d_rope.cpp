// Testbench runner of d_rope: the case's commands and input streams in, one call (commands
// until END), every output word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_rope(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> rope_tab;
  hls::stream<vec_t> y_qkv;
  hls::stream<vec_t> qkv_r;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(rope_tab, dir, "rope_tab");
  dk_tb::feed<VEC_W + 1>(y_qkv, dir, "y_qkv");
  d_rope(cmd, done, rope_tab, y_qkv, qkv_r);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<VEC_W + 1>(qkv_r, dir, "qkv_r", VEC_W);
  const size_t left = cmd.size() + rope_tab.size() + y_qkv.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
