// The TAPA flow test's host: n words in frames of `per` through the graph; each comes out
// one larger, the last word of a frame marked in bit 31.
// --fault flips one bit of one input word (of the last call) after the expected output was
// taken (a planted fault the comparison must report); --calls runs the kernel that many
// times, one call after another.
#include <cstdint>
#include <cstdio>
#include <vector>

#include <gflags/gflags.h>
#include <tapa.h>

void FlowTop(tapa::mmap<const uint32_t> src, tapa::mmap<uint32_t> dst, uint32_t n,
             uint32_t per, uint32_t per_f, uint32_t frames);

DEFINE_string(bitstream, "", "path to the xo; software simulation if empty");
DEFINE_bool(fault, false, "plant a fault: one input bit flipped");
DEFINE_int32(calls, 1, "kernel calls one after another, each with its own words");

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  const uint32_t per = 8, n = 25 * per;
  uint32_t x = 12345;
  int bad = 0;
  for (int call = 0; call < FLAGS_calls; ++call) {
    std::vector<uint32_t> src(n), dst(n, 0), want(n);
    for (uint32_t i = 0; i < n; ++i) {
      x = x * 1103515245u + 12345u;
      src[i] = x & 0x3fffffffu;
      want[i] = (src[i] + 1) ^ ((i % per == per - 1) ? 0x80000000u : 0u);
    }
    if (FLAGS_fault && call == FLAGS_calls - 1) src[n / 2] ^= 1u << 7;
    tapa::invoke(FlowTop, FLAGS_bitstream, tapa::read_only_mmap<const uint32_t>(src),
                 tapa::write_only_mmap<uint32_t>(dst), n, per, per, n / per);
    for (uint32_t i = 0; i < n; ++i) bad += dst[i] != want[i];
  }
  std::printf("%u words, %d differ: %s\n", n * FLAGS_calls, bad, bad ? "FAIL" : "PASS");
  return bad != 0;
}
