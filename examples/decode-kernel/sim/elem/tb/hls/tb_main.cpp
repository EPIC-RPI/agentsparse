// C testbench of the element tasks: every case under VEC_DIR (model/gen_vectors.py) is run
// by the runner of its task (meta "task": the kernel's unit id, 0 for the own-function
// vectors) and must match the golden words bit for bit. Each case is one call of the task
// (one invocation per kernel call, commands until END).
#include "dk_tb.h"

int run_dk_own(const std::string &dir);
int run_d_norm(const std::string &dir);
int run_d_quant(const std::string &dir);
int run_d_swiglu(const std::string &dir);
int run_d_rope(const std::string &dir);
int run_d_rscale(const std::string &dir);
int run_d_state(const std::string &dir);
int run_d_argmax(const std::string &dir);
int run_d_had(const std::string &dir);
int run_d_hadq(const std::string &dir);
int run_d_hadqf(const std::string &dir);

static int run_case(const std::string &dir) {
  switch (hls_tb::meta(dir, "task")) {
    case 0: return run_dk_own(dir);
    case 2: return run_d_state(dir);
    case 3: return run_d_norm(dir);
    case 4: return run_d_quant(dir);
    case 7: return run_d_rscale(dir);
    case 8: return run_d_rope(dir);
    case 15: return run_d_swiglu(dir);
    case 16: return run_d_argmax(dir);
    case 20: return run_d_had(dir);
    case 23: return run_d_hadq(dir);
    case 24: return run_d_hadqf(dir);
    default: fprintf(stderr, "  unknown task in %s\n", dir.c_str()); return 1;
  }
}

int main() { return hls_tb::run_all(run_case); }
