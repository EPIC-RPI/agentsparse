// C testbench for sparsify_hls: every case under VEC_DIR (written by model/gen_vectors.py
// from the golden model) must match bit for bit, for the magnitude stage and for the top.
// Expected values are only ever read, never re-derived (rule G5). The unit is
// free-running: one call per element, its kept counter running across the cases, so each
// case's meta.json carries the golden count after that case (`kept_total`) and the cases
// run in the order cases.txt lists them.
#include "hls_tb.h"
#include "hls_tb_stall.h"
#include "sparsify_stages.h"

static int run_case(const std::string &dir) {
  const int n = (int)hls_tb::meta(dir, "n");
  const thresh_t threshold = (thresh_t)hls_tb::meta(dir, "threshold");
  const long long ref_total = hls_tb::meta(dir, "kept_total");
  const auto x = hls_tb::load<int32_t>(dir, "x", n, n);
  const auto mag_ref = hls_tb::load<uint32_t>(dir, "mag_ref", n, n);
  const auto out_ref = hls_tb::load<int32_t>(dir, "out_ref", n, n);
  const auto keep_ref = hls_tb::load<uint8_t>(dir, "keep_ref", n, n);
  hls::stream<data_t> in_s;
  hls::stream<word_t> out_s;
  count_t count = 0;
  // the stall step's words of this case (study.toml [stall]): the input as fed, the output
  // words packed from the golden arrays (keep flag above the data bits)
  std::vector<uint64_t> word_ref(n);
  for (int i = 0; i < n; i++)
    word_ref[i] = ((uint64_t)keep_ref[i] << DATA_W) |
                  ((uint64_t)(uint32_t)out_ref[i] & ((1ull << DATA_W) - 1));
  hls_tb::stall_stream(dir, "in_s", x, DATA_W);
  hls_tb::stall_stream(dir, "out_s", word_ref, DATA_W + 1);
  hls_tb::stall_scalar(dir, "threshold", (long long)threshold);

  int mismatches = 0;
  for (int i = 0; i < n; i++) {  // stage magnitude
    const uint32_t got = (uint32_t)magnitude((data_t)x[i]);
    if (got != mag_ref[i] && mismatches++ < 8) fprintf(stderr, "  |%d|: got %u\n", x[i], got);
  }
  for (int i = 0; i < n; i++) {  // the top, one call per element
    in_s.write((data_t)x[i]);
    sparsify_hls(in_s, out_s, threshold, &count);
    const word_t w = out_s.read();
    const int32_t data = (int32_t)(data_t)(data_bits_t)w;  // the low DATA_W bits, signed
    const int keep = (int)((w >> DATA_W) & 1);
    if ((data != out_ref[i] || keep != keep_ref[i]) && mismatches++ < 8)
      fprintf(stderr, "  [%d] x=%d out=%d ref=%d keep=%d ref=%d\n", i, x[i], data, out_ref[i],
              keep, keep_ref[i]);
  }
  if ((long long)count != ref_total) {
    fprintf(stderr, "  kept_count=%llu ref=%lld\n", (unsigned long long)count, ref_total);
    mismatches++;
  }
  return mismatches;
}

int main() { return hls_tb::run_all(run_case); }
