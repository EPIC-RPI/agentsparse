// Helpers for a study's C testbench (tb/hls/tb_<top>.cpp), shipped with the agentsparse
// package and put on the include path by `asp regress`; never copied into a study.
//
// Vectors are written by the study's model/gen_vectors.py through
// agentsparse.flow.vectors: VEC_DIR/cases.txt lists case directories, each holding raw
// little-endian arrays (<name>.bin) and meta.json with integer scalars. The testbench
// compares against the golden arrays and never re-derives an expected value (rule G5).
//
// VEC_DIR is passed unquoted as a compile define and stringified here: Vitis strips quotes
// from -cflags. Output protocol, read by the driver: one "TB case=<name> mismatches=<n>"
// line per case, then exactly "TB PASS" or "TB FAIL".
#ifndef HLS_TB_H
#define HLS_TB_H

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define HLS_TB_STR2(x) #x
#define HLS_TB_STR(x) HLS_TB_STR2(x)

namespace hls_tb {

inline std::string vec_dir() { return HLS_TB_STR(VEC_DIR); }

inline std::string slurp(const std::string &path) {
  FILE *f = fopen(path.c_str(), "r");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    exit(2);
  }
  std::string s;
  char buf[4096];
  size_t k;
  while ((k = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, k);
  fclose(f);
  return s;
}

// `count` elements of T from <dir>/<name>.bin, zero-padded to `pad_to` (cosim copies
// `depth` elements from every m_axi pointer, so buffers must be at least that long).
template <typename T>
std::vector<T> load(const std::string &dir, const char *name, size_t count, size_t pad_to) {
  const std::string path = dir + "/" + name + ".bin";
  std::vector<T> v(count);
  FILE *f = fopen(path.c_str(), "rb");
  if (!f || fread(v.data(), sizeof(T), count, f) != count) {
    fprintf(stderr, "cannot read %s (%zu elements)\n", path.c_str(), count);
    exit(2);
  }
  fclose(f);
  if (pad_to > count) v.resize(pad_to, T(0));
  return v;
}

// Integer scalar `key` of <dir>/meta.json (flat JSON written by flow.vectors).
inline long long meta(const std::string &dir, const char *key) {
  const std::string json = slurp(dir + "/meta.json");
  const std::string pat = std::string("\"") + key + "\": ";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) {
    fprintf(stderr, "%s/meta.json lacks %s\n", dir.c_str(), key);
    exit(2);
  }
  return atoll(json.c_str() + pos + pat.size());
}

// Run `run_case(dir)` (returns its mismatch count) for every case; print the protocol.
template <typename F>
int run_all(F run_case) {
  const std::string root = vec_dir();
  const std::string cases = slurp(root + "/cases.txt");
  int ncases = 0, bad = 0;
  size_t start = 0;
  while (start < cases.size()) {
    size_t end = cases.find('\n', start);
    if (end == std::string::npos) end = cases.size();
    const std::string name = cases.substr(start, end - start);
    start = end + 1;
    if (name.empty()) continue;
    ncases++;
    const int mismatches = run_case(root + "/" + name);
    printf("TB case=%s mismatches=%d\n", name.c_str(), mismatches);
    bad += mismatches != 0;
  }
  const bool ok = ncases > 0 && bad == 0;
  printf("TB %d case(s), %d failing\n", ncases, bad);
  printf(ok ? "TB PASS\n" : "TB FAIL\n");
  return ok ? 0 : 1;
}

}  // namespace hls_tb

#endif
