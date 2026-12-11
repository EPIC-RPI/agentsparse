// C testbench of the memory tasks: every case under VEC_DIR (model/gen_vectors.py, from the
// golden model on the kernel emulator's images) runs its task's Vitis top once with every
// input stream filled from the golden words beforehand, a memory channel's read data and
// write responses included (the golden gives the beats at the addresses the task must
// ask for, in order); then every output stream, the address channels included, must equal
// the golden words exactly, with no word missing or extra. Expected values are only read
// (rule G5). Under plain g++ the streams are unbounded, so the task never waits on a full
// output; the back-pressure cases are the TAPA runs and asp harness stall (tapa/).
#ifndef TB_MEM_H
#define TB_MEM_H
#include <string>
#include <vector>

#include "dk_mem.h"
#include "hls_tb.h"

inline std::string g_dir;
inline int g_bad = 0;

inline int nbytes(int bits) { return (bits + 7) / 8; }

// the golden words of stream `s` (W bits each, ceil(W / 8) bytes little-endian a word)
template <int W>
inline std::vector<HLS_UINT(W)> words(const char *s) {
  const long long n = hls_tb::meta(g_dir, (std::string("n_") + s).c_str());
  const int nb = nbytes(W);
  std::vector<uint8_t> raw;
  if (n > 0) raw = hls_tb::load<uint8_t>(g_dir, s, (size_t)n * nb, (size_t)n * nb);
  std::vector<HLS_UINT(W)> v((size_t)n);
  for (long long i = 0; i < n; i++) {
    HLS_UINT(W) x = 0;
    for (int b = 0; b < nb; b++) {
      const int hi = 8 * b + 7 < W ? 8 * b + 7 : W - 1;
      x(hi, 8 * b) = raw[(size_t)i * nb + b];
    }
    v[(size_t)i] = x;
  }
  return v;
}

template <int W, class S>
inline void fill(S &st, const char *s) {
  for (const auto &w : words<W>(s)) st.write(w);
}

// every word of an output stream against the golden; word `mask_at`'s value field is
// cleared (a cycle count the golden does not predict)
template <int W, class S>
inline void expect(S &st, const char *s, long long mask_at = -1) {
  const auto want = words<W>(s);
  int bad = 0;
  size_t i = 0;
  for (; !st.empty(); i++) {
    HLS_UINT(W) got = st.read();
    if ((long long)i == mask_at) got(63, 0) = 0;
    if (i >= want.size() || got != want[i]) {
      if (bad < 3) fprintf(stderr, "  %s[%zu] differs\n", s, i);
      bad++;
    }
  }
  if (i < want.size()) {
    fprintf(stderr, "  %s: %zu words, %zu expected\n", s, i, want.size());
    bad++;
  }
  g_bad += bad;
}

#endif
