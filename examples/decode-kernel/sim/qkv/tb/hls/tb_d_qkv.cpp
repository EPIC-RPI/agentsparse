// C testbench of d_qkv: every case under VEC_DIR (model/gen_vectors.py) is one call of the
// task (commands until END); every output word and done token must equal the golden one,
// and no input word may be left unread. Expected values are only read (rule G5).
// dk_tb.h (and with it hls_tb.h) first: hls_tb.h stringifies the unquoted VEC_DIR, whose
// point directory names parameters (G_Q-2_HEAD_DIM-16); were params.h read before it, those
// names would expand inside the path (a framework limitation noted by the study).
#include "dk_tb.h"
#include "dk_qkv.h"

static int run_case(const std::string &dir) {
  hls::stream<cmd_t> cmd;
  hls::stream<done_t> done;
  hls::stream<vec_t> qkv_r;
  hls::stream<kw_t> kvtab_rd, pr_q;
  hls::stream<kw_t> kv_tok[N_KV], frame[N_ENG];
  hls::stream<w32_t> kv_ack[N_KV], asig;
  dk_tb::feed<128>(cmd, dir, "cmd");
  dk_tb::feed<VEC_W + 1>(qkv_r, dir, "qkv_r");
  dk_tb::feed<257>(kvtab_rd, dir, "kvtab_rd");
  for (int j = 0; j < N_KV; j++) dk_tb::feed<32>(kv_ack[j], dir, "kv_ack" + std::to_string(j));
  d_qkv(cmd, done, qkv_r, kvtab_rd, kv_tok, kv_ack, frame, asig, pr_q);
  int bad = dk_tb::check_done(done, dir);
  for (int j = 0; j < N_KV; j++)
    bad += dk_tb::check<257>(kv_tok[j], dir, "kv_tok" + std::to_string(j), 256);
  for (int e = 0; e < N_ENG; e++)
    bad += dk_tb::check<257>(frame[e], dir, "frame" + std::to_string(e), 256);
  bad += dk_tb::check<32>(asig, dir, "asig", -1);
  bad += dk_tb::check<257>(pr_q, dir, "pr_q", 256);
  size_t left = cmd.size() + qkv_r.size() + kvtab_rd.size();
  for (int j = 0; j < N_KV; j++) left += kv_ack[j].size();
  if (left) fprintf(stderr, "  %zu input words left unread\n", left);
  return bad + (int)left;
}

int main() { return hls_tb::run_all(run_case); }
