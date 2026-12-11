// Testbench runner of d_argmax: the case's commands and input streams in, one call (commands
// until END), every output word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_argmax(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> y_logit;
  hls::stream<tok_t> pr_tok;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(y_logit, dir, "y_logit");
  d_argmax(cmd, done, y_logit, pr_tok);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<256>(pr_tok, dir, "pr_tok", -1);
  const size_t left = cmd.size() + y_logit.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
