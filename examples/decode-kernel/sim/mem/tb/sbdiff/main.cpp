// Differential test of the small-buffer split, adopted from the review (2026-11-28); run.sh builds and runs it.
#include "io.h"
#include "params.h"
#include <random>
#include <cstdio>
#include <algorithm>
static std::mt19937_64 rng;
static uint64_t R(uint64_t n) { return n ? rng() % n : 0; }
static W257 hdr(uint64_t off, uint64_t beats, bool wr, bool eoc, int last) {
  W257 w = 0; w(31, 0) = off; w(47, 32) = beats; w[48] = wr; w[49] = eoc;
  w[256] = last < 0 ? !wr : last; return w;
}
static ap_uint<256> rnd256() { ap_uint<256> d = 0; for (int i = 0; i < 4; i++) d(64 * i + 63, 64 * i) = rng(); return d; }
struct Reg { uint64_t base, bytes; };
static Reg own(int M, int c) {
  if (M == 0) { if (c == 0) return {SBA_EMB_BASE, SBA_EMB_BYTES}; if (c == 1) return {SBA_GAIN_BASE, SBA_GAIN_BYTES}; return {SBA_TAB_BASE, SBA_TAB_BYTES}; }
  if (c == 0) return {SBB_ROPE_BASE, SBB_ROPE_BYTES}; if (c == 1) return {SBB_DUMP_BASE, SBB_DUMP_BYTES}; return {SBB_STAT_BASE, SBB_STAT_BYTES};
}
static uint64_t beat_sum = 0;
static void request(int M, int c, std::vector<W257> &q) {
  int kind = R(14);
  Reg g = own(M, c), o = own(M, (c + 1 + R(2)) % 3);
  uint64_t rb = g.bytes / 32, maxb = std::min<uint64_t>(rb, 400);
  uint64_t b = 1 + R(maxb), off = g.base + 32 * R(rb - b + 1);
  bool wr = R(2);
  switch (kind) {
    case 0: off = o.base; break;                          // another client's region
    case 1: off += 16; break;                              // unaligned
    case 2: b = 0; break;                                  // zero beats
    case 3: off = g.base + g.bytes - 32 * (b > 1 ? b - 1 : 0); b = b + 1; break;  // crosses the end
    case 4: if (R(4) == 0) { b = 65535; off = g.base; } break;  // the largest (refused unless region holds it)
    case 5: if (rb >= 1) { b = std::min<uint64_t>(rb, 65535); off = g.base; } break;  // whole region
    default: break;
  }
  beat_sum += b + 2;
  if (!wr) { q.push_back(hdr(off, b, false, false, -1)); return; }
  int fk = R(8);  // the frame: exact, short, long, header-only, empty-last
  if (fk == 0) { q.push_back(hdr(off, b, true, false, 1)); return; }  // header carries last
  uint64_t n = b; if (fk == 1 && b > 1) n = b - 1 - R(b - 1); else if (fk == 2) n = b + 1 + R(3); else if (fk == 3 && b == 0) n = 1;
  if (n == 0) n = 1;
  q.push_back(hdr(off, b, true, false, -1));
  for (uint64_t i = 0; i < n; i++) { W257 d = 0; d(255, 0) = rnd256(); d[256] = i == n - 1; q.push_back(d); }
  beat_sum += n;
}
int main(int argc, char **argv) {
  long hist[2][11] = {}; size_t maxrun = 0; int runs = argc > 1 ? atoi(argv[1]) : 200; int bad = 0;
  for (int t = 0; t < runs; t++) {
    rng.seed(1000 + t); beat_sum = 0;
    int M = t % 2;
    std::vector<W257> req[3];
    for (int c = 0; c < 3; c++) {
      int n = R(6);
      for (int i = 0; i < n; i++) request(M, c, req[c]);
      if (R(10) != 0 || t < 20) req[c].push_back(hdr(0, 0, false, true, 1));  // end of call
      else { /* this client never ends: skip (would hang both) */ req[c].push_back(hdr(0, 0, false, true, 1)); }
      if (R(8) == 0) { req[c].push_back(hdr(0, 0, false, true, 1)); }         // ends twice
      if (R(8) == 0) { request(M, c, req[c]); }                              // a request after its end
    }
    std::vector<ap_uint<256>> rd(beat_sum + 16);
    for (size_t i = 0; i < rd.size(); i++) { rd[i] = 0; rd[i](63, 0) = 0x9e3779b97f4a7c15ULL * (i + 1); }
    Out a, b;
    run_old(M, req, rd, beat_sum + 16, a);
    run_new(M, req, rd, beat_sum + 16, b);
    bool ok = true;
    for (int c = 0; c < 3; c++) { if (a.rsp[c] != b.rsp[c]) { ok = false; fprintf(stderr, "t%d M%d rsp%d differs (%zu vs %zu words)\n", t, M, c, a.rsp[c].size(), b.rsp[c].size()); }
      if (a.left_req[c] != b.left_req[c]) { ok = false; fprintf(stderr, "t%d left req%d %zu vs %zu\n", t, c, a.left_req[c], b.left_req[c]); } }
    if (a.ra != b.ra) { ok = false; fprintf(stderr, "t%d ra differs\n", t); }
    if (a.wa != b.wa) { ok = false; fprintf(stderr, "t%d wa differs\n", t); }
    if (a.wd != b.wd) { ok = false; fprintf(stderr, "t%d wd differs\n", t); }
    if (a.rd_used != b.rd_used || a.wb_used != b.wb_used) { ok = false; fprintf(stderr, "t%d rd/wb used differ\n", t); }
    size_t words = 0; for (int c = 0; c < 3; c++) words += a.rsp[c].size();
    for (int c = 0; c < 3; c++) { size_t run = 0; for (auto &w : a.rsp[c]) { run++; if (w[256]) { int st = (int)w(7,0).to_uint64(); hist[M][st > 9 ? 10 : st]++; maxrun = std::max(maxrun, run); run = 0; } } }
    if (!ok) bad++;
    if (t < 6 || !ok) printf("t%d M%d reqwords %zu/%zu/%zu rspwords %zu ra %zu wa %zu left %zu/%zu/%zu %s\n", t, M, req[0].size(), req[1].size(), req[2].size(), words, a.ra.size(), a.wa.size(), a.left_req[0], a.left_req[1], a.left_req[2], ok ? "same" : "DIFF");
  }
  for (int m = 0; m < 2; m++) printf("M%d status 0:%ld 8:%ld 9:%ld\n", m, hist[m][0], hist[m][8], hist[m][9]);
  printf("longest answer %zu words\n", maxrun);
  printf("%d of %d runs differ\n", bad, runs);
  return bad != 0;
}
