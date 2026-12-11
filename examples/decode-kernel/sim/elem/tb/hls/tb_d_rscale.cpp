// Testbench runner of d_rscale: the case's commands and input streams in, one call (commands
// until END), every output word and done token against the golden ones, no input left.
#include "dk_elem.h"
#include "dk_tb.h"

int run_d_rscale(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<xs_t> xs;
  hls::stream<acc_t> acc;
  hls::stream<vec_t> y_qkv;
  hls::stream<vec_t> y_res;
  hls::stream<vec_t> y_gu;
  hls::stream<vec_t> y_logit;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<64>(xs, dir, "xs");
  dk_tb::feed<129>(acc, dir, "acc");
  d_rscale(cmd, done, xs, acc, y_qkv, y_res, y_gu, y_logit);
  int bad = dk_tb::check_done(done, dir);
  bad += dk_tb::check<VEC_W + 1>(y_qkv, dir, "y_qkv", VEC_W);
  bad += dk_tb::check<VEC_W + 1>(y_res, dir, "y_res", VEC_W);
  bad += dk_tb::check<VEC_W + 1>(y_gu, dir, "y_gu", VEC_W);
  bad += dk_tb::check<VEC_W + 1>(y_logit, dir, "y_logit", VEC_W);
  const size_t left = cmd.size() + xs.size() + acc.size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}
