// Testbench runner of d_state: the case's commands and input streams in, one call (commands
// until END), every output word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_state(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> emb_h;
  hls::stream<vec_t> y_res;
  hls::stream<vec_t> h;
  hls::stream<vec_t> pr_h;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(emb_h, dir, "emb_h");
  dk_tb::feed<VEC_W + 1>(y_res, dir, "y_res");
  d_state(cmd, done, emb_h, y_res, h, pr_h);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<VEC_W + 1>(h, dir, "h", VEC_W);
  bad += dk_tb::check<VEC_W + 1>(pr_h, dir, "pr_h", VEC_W);
  const size_t left = cmd.size() + emb_h.size() + y_res.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
