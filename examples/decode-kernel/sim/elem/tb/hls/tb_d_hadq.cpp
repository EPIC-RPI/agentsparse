// Testbench runner of d_hadq: the case's commands and nq, aq, mq in, one call (commands until END),
// every xq, xs and pr_tap word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_hadq(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> nq, aq, mq;
  hls::stream<xq_t> xq, pr_tap;
  hls::stream<xs_t> xs;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(nq, dir, "nq");
  dk_tb::feed<VEC_W + 1>(aq, dir, "aq");
  dk_tb::feed<VEC_W + 1>(mq, dir, "mq");
  d_hadq(cmd, done, nq, aq, mq, xq, xs, pr_tap);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<XQ_W + 1>(xq, dir, "xq", XQ_W);
  bad += dk_tb::check<64>(xs, dir, "xs", -1);
  bad += dk_tb::check<XQ_W + 1>(pr_tap, dir, "pr_tap", XQ_W);
  const size_t left = cmd.size() + nq.size() + aq.size() + mq.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
