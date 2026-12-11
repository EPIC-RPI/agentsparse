// The task bench of d_anorm: every case of a cases file (gen_anorm.py: frames, sigmas, the
// emulator's expected words, the expected status) through the top, one call a case (the
// command, then END); every output word and both done tokens compared. Exit 0 when all
// cases are exact.
//   tb_anorm CASES.txt
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "d_anorm_top.h"

template <int W>
static ap_uint<W> hex(const std::string &s) {
  ap_uint<W> v = 0;
  for (char c : s) v = (v << 4) | (ap_uint<W>)(unsigned)(c <= '9' ? c - '0' : c - 'a' + 10);
  return v;
}

int main(int argc, char **argv) {
  std::ifstream f(argc > 1 ? argv[1] : "cases.txt");
  std::string line;
  int bad = 0, n = 0;
  static hls::stream<cmd_t> cmd;
  static hls::stream<done_t> done;
  // two named streams (engine 1 stays empty at E = 1): elements of an array were not
  // recorded by Vitis HLS 2023.2's co-simulation wrapper, and the RTL run then waits
  // for beats that never come
  static hls::stream<aout_t> aout_a("aout0"), aout_b("aout1");
  hls::stream<aout_t> *aout[2] = {&aout_a, &aout_b};
  static hls::stream<fb_t> asig;
  static hls::stream<vec_t> aq;
  std::string name;
  int st = 0, n_out = 0, op = 0, a1 = 0, flags = 0;
  std::vector<std::string> exp;
  auto run = [&]() {
    cmd_t c = 0;
    c(7, 0) = op;
    c(15, 8) = op == 2 ? 15 : 1;
    c(31, 24) = flags;
    c(127, 96) = a1;
    cmd.write(c);
    cmd_t e = 0;
    e(7, 0) = OP_END;
    e(15, 8) = 15;
    cmd.write(e);
    d_anorm(cmd, done, aout_a, aout_b, asig, aq);
    bool ok = true;
    const done_t t = done.read();
    ok = ok && (int)(unsigned)t(79, 72) == st && (unsigned)t(71, 64) == UNIT_ANORM;
    const done_t te = done.read();
    ok = ok && (unsigned long long)te(63, 0) == 1 && (unsigned)te(87, 80) == 15;
    for (int i = 0; i < n_out; i++) {
      if (aq.empty()) { ok = false; break; }
      const vec_t w = aq.read();
      ok = ok && w == hex<VEC_W + 1>(exp[i]);
    }
    ok = ok && aq.empty() && asig.empty() && done.empty();
    for (int k = 0; k < 2; k++) ok = ok && aout[k]->empty();
    while (!aq.empty()) aq.read();
    while (!asig.empty()) asig.read();
    for (int k = 0; k < 2; k++) while (!aout[k]->empty()) aout[k]->read();
    printf("%-8s %s (status %d, %d words)\n", name.c_str(), ok ? "exact" : "DIFFERS", st, n_out);
    bad += !ok;
    n++;
  };
  bool have = false;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string k;
    is >> k;
    if (k == "cfg") {
      int kv, e, g, hd;
      is >> kv >> e >> g >> hd;
      if (kv != AN_KV || e != AN_E || g != G_Q || hd != HEAD_DIM) {
        printf("the cases are not this build's configuration\n");
        return 2;
      }
    } else if (k == "case") {
      if (have) run();
      have = true;
      exp.clear();
      is >> name >> st >> n_out >> op >> a1 >> flags;
    } else if (k == "sig") {
      std::string s;
      while (is >> s) asig.write((fb_t)hex<32>(s));
    } else if (k == "eng") {
      int e;
      std::string s;
      is >> e;
      while (is >> s) {
        aout_t w = hex<256>(s.substr(1));
        w[256] = s[0] == '1';
        aout[e]->write(w);
      }
    } else if (k == "exp") {
      std::string s;
      while (is >> s) exp.push_back(s);
    }
  }
  if (have) run();
  printf("d_anorm: %d of %d cases exact\n", n - bad, n);
  return bad ? 1 : 0;
}
