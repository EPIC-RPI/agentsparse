// C simulation test bench of pair.cpp (written for tests/test_stall_hls.py): feeds
// GROUPS groups of seeded words on a and b, checks out[i] = 3 a[i] + b[i] and writes the
// streams as `asp harness stall` reads them (one hex word a line) into the directory
// given as argv[1]: a.hex, b.hex (inputs) and out.hex (the task's output in C
// simulation). Prints "TB PASS" and returns 0 when every word agrees.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <hls_stream.h>

void pair_top(hls::stream<uint32_t>& a, hls::stream<uint32_t>& b,
              hls::stream<uint32_t>& out, uint32_t groups);

static const uint32_t GROUPS = 4, N = GROUPS * 8;

static bool dump(const std::string& path, const std::vector<uint32_t>& words) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  for (uint32_t w : words) std::fprintf(f, "%08x\n", w);
  return std::fclose(f) == 0;
}

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  uint32_t x = 12345u;  // xorshift32, fixed seed
  std::vector<uint32_t> va(N), vb(N), vo;
  hls::stream<uint32_t> a, b, out;
  for (uint32_t i = 0; i < N; ++i) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    va[i] = x & 0xffff;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    vb[i] = x & 0xffff;
    a.write(va[i]);
    b.write(vb[i]);
  }
  pair_top(a, b, out, GROUPS);
  int errors = 0;
  for (uint32_t i = 0; i < N; ++i) {
    if (out.empty()) { std::printf("missing out[%u]\n", i); ++errors; break; }
    uint32_t got = out.read();
    vo.push_back(got);
    if (got != 3 * va[i] + vb[i]) ++errors;
  }
  if (!out.empty() || !a.empty() || !b.empty()) ++errors;
  if (!dump(dir + "/a.hex", va) || !dump(dir + "/b.hex", vb) || !dump(dir + "/out.hex", vo)) {
    std::printf("cannot write the stream files to %s\n", dir.c_str());
    return 2;
  }
  std::printf(errors ? "TB FAIL %d\n" : "TB PASS\n", errors);
  return errors ? 1 : 0;
}
