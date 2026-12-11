// C testbench of the memory tasks: every case under VEC_DIR (model/gen_vectors.py, from the
// golden model on the kernel emulator's images) runs its task's Vitis top once with every
// input stream filled from the golden words beforehand, a memory channel's read data and
// write responses included (the golden gives the beats at the addresses the task must
// ask for, in order); then every output stream, the address channels included, must equal
// the golden words exactly, with no word missing or extra (tb_mem.h). Expected values are
// only read (rule G5). Under plain g++ the streams are unbounded, so the task never waits
// on a full output; back-pressure is the TAPA runs' and asp harness stall's (tapa/).
#include "tb_mem.h"

int tb_w_rd(const std::string &dir);
int tb_kv_mem(const std::string &dir);
int tb_kv_app(const std::string &dir);
int tb_g_rd(const std::string &dir);
int tb_r_rd(const std::string &dir);
int tb_e_rd(const std::string &dir);
int tb_attn_rmux(const std::string &dir);
int tb_p_wr(const std::string &dir);
int tb_t_rd(const std::string &dir);
int tb_sb_rd(const std::string &dir);
int tb_sb_rw(const std::string &dir);

static int run_case(const std::string &dir) {
  g_dir = dir;
  g_bad = 0;
  switch ((int)hls_tb::meta(dir, "task")) {  // model/gen_vectors.py TASKS
    case 0: return tb_w_rd(dir);
    case 1: return tb_kv_mem(dir);
    case 2: return tb_kv_app(dir);
    case 3: return tb_g_rd(dir);
    case 4: return tb_r_rd(dir);
    case 5: return tb_e_rd(dir);
    case 7: return tb_attn_rmux(dir);
    case 8: return tb_p_wr(dir);
    case 9: return tb_t_rd(dir);
    case 10: return tb_sb_rd(dir);
    case 11: return tb_sb_rw(dir);
    default: fprintf(stderr, "  no Vitis top for this case\n"); return 1;
  }
}

int main() { return hls_tb::run_all(run_case); }
