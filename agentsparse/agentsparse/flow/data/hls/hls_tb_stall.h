// Stall vectors for the stall step of `asp regress` (study.toml [stall]), shipped with the
// agentsparse package beside hls_tb.h and put on the include path by `asp regress`; never
// copied into a study. A header of its own, so that adding it changed no file an earlier
// record of a study's C simulation names.
//
// What one call of the top reads and writes on each stream: the step runs the generated
// RTL under seeded back-pressure and compares its output words with these. Written beside
// the case, under VEC_DIR/stall/<case>/: <stream>.hex (one hex word a line, `width` bits;
// a negative value in two's complement) and <scalar>.scalar (its decimal value). Name a
// stream and a scalar as the top's C argument is named. A word wider than 64 bits, or a
// value that does not fit `width` bits, stops the testbench (exit 2) with the reason: it
// is never cut to fit, which would fail a correct design with a mismatch.
#ifndef HLS_TB_STALL_H
#define HLS_TB_STALL_H

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace hls_tb {

// VEC_DIR/stall/<case>, made when missing; `case_dir` is the case's directory (run_case's).
inline std::string stall_dir(const std::string &case_dir) {
  const size_t cut = case_dir.find_last_of('/');
  const std::string root = cut == std::string::npos ? "." : case_dir.substr(0, cut);
  const std::string dir = root + "/stall/" + case_dir.substr(cut + 1);
  mkdir((root + "/stall").c_str(), 0755);
  mkdir(dir.c_str(), 0755);
  return dir;
}

template <typename T>
void stall_stream(const std::string &case_dir, const char *stream, const std::vector<T> &words,
                  int width) {
  if (width < 1 || width > 64) {
    fprintf(stderr, "hls_tb::stall_stream(%s): width %d: from 1 to 64 bits (a wider "
            "stream's words cannot be written by this helper; give the step a spec and "
            "its own files)\n", stream, width);
    exit(2);
  }
  const std::string path = stall_dir(case_dir) + "/" + stream + ".hex";
  FILE *f = fopen(path.c_str(), "w");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    exit(2);
  }
  const unsigned long long mask = width == 64 ? ~0ull : (1ull << width) - 1;
  for (size_t i = 0; i < words.size(); i++) {
    const long long v = (long long)words[i];
    const unsigned long long u = (unsigned long long)v;
    // fits: no bit above the width, or (a negative value) every bit above it set
    const bool fits = width == 64 || (u & ~mask) == 0 || (v < 0 && (u | mask) == ~0ull);
    if (!fits) {
      fprintf(stderr, "hls_tb::stall_stream(%s): word %zu (0x%llx) does not fit %d bits\n",
              stream, i, u, width);
      exit(2);
    }
    fprintf(f, "%llx\n", u & mask);
  }
  fclose(f);
}

inline void stall_scalar(const std::string &case_dir, const char *name, long long value) {
  const std::string path = stall_dir(case_dir) + "/" + name + ".scalar";
  FILE *f = fopen(path.c_str(), "w");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    exit(2);
  }
  fprintf(f, "%lld\n", value);
  fclose(f);
}

}  // namespace hls_tb

#endif
