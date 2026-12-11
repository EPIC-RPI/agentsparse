// Shared pieces of the element tasks' C testbench: stream words from the golden vectors
// (model/gen_vectors.py) into hls::stream, and every output word compared with its golden
// word. A word is stored as ceil(W / 32) little-endian uint32 chunks in <stream>.bin, the
// word count in meta.json as <stream>_n; <stream>_care.bin (uint8) marks the words whose
// value is defined (after a status 3 only the last bit is compared). Expected values are
// only read, never derived here (rule G5).
#ifndef DK_TB_H
#define DK_TB_H
#include <cstdio>
#include <string>
#include <vector>

#include "hls_tb.h"
#include "dk_words.h"

namespace dk_tb {

inline long long count(const std::string &dir, const std::string &name) {
  return hls_tb::meta(dir, (name + "_n").c_str());
}

template <int W>
std::vector<HLS_UINT(W)> words(const std::string &dir, const std::string &name) {
  const int K = (W + 31) / 32;
  const long long n = count(dir, name);
  std::vector<HLS_UINT(W)> out;
  if (n == 0) return out;
  const auto raw = hls_tb::load<uint32_t>(dir, name.c_str(), (size_t)(n * K), (size_t)(n * K));
  for (long long i = 0; i < n; i++) {
    HLS_UINT(W) w = 0;
    for (int k = K - 1; k >= 0; k--) w = (w << 32) | (HLS_UINT(W))raw[i * K + k];
    out.push_back(w);
  }
  return out;
}

template <int W>
void feed(hls::stream<HLS_UINT(W)> &s, const std::string &dir, const std::string &name) {
  for (const auto &w : words<W>(dir, name)) s.write(w);
}

// Compare stream `s` with the golden words of `name` (+ "_ref"); `last_bit` is the bit a
// word's last flag sits at (-1: none), the only bit compared where care is 0.
template <int W>
int check(hls::stream<HLS_UINT(W)> &s, const std::string &dir, const std::string &name,
          int last_bit) {
  const auto ref = words<W>(dir, name + "_ref");
  const long long n = (long long)ref.size();
  std::vector<uint8_t> care;
  if (n) care = hls_tb::load<uint8_t>(dir, (name + "_ref_care").c_str(), (size_t)n, (size_t)n);
  int bad = 0;
  if ((long long)s.size() != n) {
    fprintf(stderr, "  %s: %lld words written, %lld expected\n", name.c_str(),
            (long long)s.size(), n);
    bad++;
  }
  for (long long i = 0; i < n && !s.empty(); i++) {
    const HLS_UINT(W) got = s.read();
    const bool eq = care[i] ? got == ref[i]
                            : (last_bit < 0 || got[last_bit] == ref[i][last_bit]);
    if (!eq && bad++ < 6)
      fprintf(stderr, "  %s[%lld]: got %s\n  %*s want %s\n", name.c_str(), i,
              got.to_string(16).c_str(), (int)name.size() + 8, "",
              ref[i].to_string(16).c_str());
  }
  while (!s.empty()) s.read();
  return bad;
}

// The done tokens: compared whole, or without the value field where done_care is 0.
inline int check_done(hls::stream<done_t> &s, const std::string &dir) {
  const auto ref = words<128>(dir, "done_ref");
  const long long n = (long long)ref.size();
  const auto care = hls_tb::load<uint8_t>(dir, "done_ref_care", (size_t)n, (size_t)n);
  int bad = 0;
  if ((long long)s.size() != n) {
    fprintf(stderr, "  done: %lld tokens, %lld expected\n", (long long)s.size(), n);
    bad++;
  }
  for (long long i = 0; i < n && !s.empty(); i++) {
    done_t got = s.read(), want = ref[i];
    if (!care[i]) {
      got(63, 0) = 0;
      want(63, 0) = 0;
    }
    if (got != want && bad++ < 6)
      fprintf(stderr, "  done[%lld]: got %s want %s\n", i, got.to_string(16).c_str(),
              want.to_string(16).c_str());
  }
  while (!s.empty()) s.read();
  return bad;
}

}  // namespace dk_tb
#endif
