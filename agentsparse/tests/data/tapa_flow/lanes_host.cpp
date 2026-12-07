// The bundle graph's host: lane k's words come out k + 1 larger, a frame's last word marked
// in bit 31; --fault flips one input bit of lane 1.
#include <cstdint>
#include <cstdio>
#include <vector>

#include <gflags/gflags.h>
#include <tapa.h>

void LanesTop(tapa::mmap<const uint32_t> s0, tapa::mmap<const uint32_t> s1,
              tapa::mmap<uint32_t> d0, tapa::mmap<uint32_t> d1, uint32_t n, uint32_t per);

DEFINE_string(bitstream, "", "path to the xo; software simulation if empty");
DEFINE_bool(fault, false, "plant a fault: one input bit of lane 1 flipped");

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  const uint32_t per = 4, n = 16 * per;
  std::vector<uint32_t> s[2], d[2], want[2];
  uint32_t x = 99;
  for (int k = 0; k < 2; ++k) {
    s[k].resize(n);
    d[k].assign(n, 0);
    want[k].resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      x = x * 1103515245u + 12345u;
      s[k][i] = x & 0x3fffffffu;
      want[k][i] = (s[k][i] + k + 1) ^ ((i % per == per - 1) ? 0x80000000u : 0u);
    }
  }
  if (FLAGS_fault) s[1][n / 2] ^= 1u << 5;
  tapa::invoke(LanesTop, FLAGS_bitstream, tapa::read_only_mmap<const uint32_t>(s[0]),
               tapa::read_only_mmap<const uint32_t>(s[1]),
               tapa::write_only_mmap<uint32_t>(d[0]), tapa::write_only_mmap<uint32_t>(d[1]),
               n, per);
  int bad = 0;
  for (int k = 0; k < 2; ++k)
    for (uint32_t i = 0; i < n; ++i) bad += d[k][i] != want[k][i];
  std::printf("%u words, %d differ: %s\n", 2 * n, bad, bad ? "FAIL" : "PASS");
  return bad != 0;
}
