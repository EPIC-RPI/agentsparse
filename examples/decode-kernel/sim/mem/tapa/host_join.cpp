// TAPA host of the joined test (tapa/dk_join.cpp): one point directory of
// model/join_l4.py in, the graph run (software simulation with the Verilated l4_unit, or
// --bitstream the XO's co-simulation), the row words compared with lin4's golden.
// --flip N flips three bits of beat N of the port image (a negative control).
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <ap_int.h>
#include <gflags/gflags.h>
#include <tapa.h>

typedef ap_uint<512> bus_t;
typedef ap_uint<256> beat_t;
void JoinTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>,
             tapa::mmap<bus_t>, uint32_t, uint64_t, uint32_t, uint32_t);

DEFINE_string(bitstream, "", "path to the XO; software simulation if empty");
DEFINE_string(case_dir, "", "a point directory of model/join_l4.py");
DEFINE_int32(flip, -1, "flip three bits of this beat of the image (negative control)");

static std::string slurp(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
static long long meta(const std::string &k) {
  const std::string j = slurp(FLAGS_case_dir + "/meta.json"), pat = "\"" + k + "\": ";
  return atoll(j.c_str() + j.find(pat) + pat.size());
}
template <int W>
static std::vector<ap_uint<W>> load(const std::string &s, int bits) {
  const std::string raw = slurp(FLAGS_case_dir + "/" + s + ".bin");
  const int nb = (bits + 7) / 8;
  std::vector<ap_uint<W>> v(raw.size() / nb);
  for (size_t i = 0; i < v.size(); i++) {
    ap_uint<W> x = 0;
    for (int b = nb - 1; b >= 0; b--) x = (x << 8) | (unsigned char)raw[i * nb + b];
    v[i] = x;
  }
  return v;
}

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  auto cmd = load<512>("cmd", 128), x = load<512>("x", 257), want = load<512>("rows", 129);
  auto mem = load<256>("mem", 256);
  if (FLAGS_flip >= 0) mem[FLAGS_flip] ^= beat_t(0x13) << 100;
  std::vector<bus_t> rows(want.size(), 0);
  const int64_t ns = tapa::invoke(
      JoinTop, FLAGS_bitstream, tapa::read_only_mmap<bus_t>(cmd), (uint32_t)cmd.size(),
      tapa::read_only_mmap<bus_t>(x), (uint32_t)x.size(), tapa::read_only_mmap<beat_t>(mem),
      tapa::write_only_mmap<bus_t>(rows), (uint32_t)rows.size(), (uint64_t)meta("cfg_user"),
      1u, 1u);
  int bad = 0;
  for (size_t i = 0; i < want.size(); i++)
    if (rows[i] != want[i] && bad++ < 3)
      printf("  row %zu: got %s want %s\n", i, rows[i].to_string(16).c_str(),
             want[i].to_string(16).c_str());
  const std::string name = FLAGS_case_dir.substr(FLAGS_case_dir.find_last_of('/') + 1);
  printf("  rows: %zu, %d differ\nCASE %s %s (kernel time %lld ns)\n", want.size(), bad,
         name.c_str(), bad ? "FAIL" : "PASS", (long long)ns);
  return bad != 0;
}
