// Testbench runner of d_had: the case's commands and input stream in, one call (commands
// until END), every output word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_had(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> mq;
  hls::stream<vec_t> mh;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(mq, dir, "mq");
  d_had(cmd, done, mq, mh);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<VEC_W + 1>(mh, dir, "mh", VEC_W);
  const size_t left = cmd.size() + mq.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
