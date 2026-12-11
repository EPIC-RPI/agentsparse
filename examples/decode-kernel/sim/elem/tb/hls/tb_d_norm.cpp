// Testbench runner of d_norm: the case's commands and input streams in, one call (commands
// until END), every output word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_norm(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> h;
  hls::stream<vec_t> gain;
  hls::stream<vec_t> nq;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(h, dir, "h");
  dk_tb::feed<VEC_W + 1>(gain, dir, "gain");
  d_norm(cmd, done, h, gain, nq);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<VEC_W + 1>(nq, dir, "nq", VEC_W);
  const size_t left = cmd.size() + h.size() + gain.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
