// C testbench of sbb's split master (G3): as tb_sb_rd, the arbiter's tagged requests and a
// write's data words relayed to the server; the write responses one a beat (TAPA's are one
// a burst, counted as beats).
#include "tb_mem.h"

template <int W, class S>
static void relay_b(S &from, S &to, const char *s) {
  const auto want = words<W>(s);
  size_t i = 0;
  int bad = 0;
  for (; !from.empty(); i++) {
    const HLS_UINT(W) got = from.read();
    if (i >= want.size() || got != want[i]) {
      if (bad < 3) fprintf(stderr, "  %s[%zu] differs\n", s, i);
      bad++;
    }
    to.write(got);
  }
  if (i < want.size()) {
    fprintf(stderr, "  %s: %zu words, %zu expected\n", s, i, want.size());
    bad++;
  }
  g_bad += bad;
}

int tb_sb_rw(const std::string &dir) {
  hls::stream<sbw_t> req[SB_CLIENTS], rsp[SB_CLIENTS], xrsp_in, xrsp;
  hls::stream<sbqb_t> xreq_out, xreq;
  hls::stream<baddr_t> ra, wa;
  hls::stream<beat_t> rd, wd;
  hls::stream<wresp_t> wb;
  fill<257>(req[0], "req0");
  fill<257>(req[1], "req1");
  fill<257>(req[2], "req2");
  fill<257>(xrsp_in, "xrsp");
  sb_arb_rw(req, rsp, xreq_out, xrsp_in);
  expect<257>(rsp[0], "rsp0");
  expect<257>(rsp[1], "rsp1");
  expect<257>(rsp[2], "rsp2");
  relay_b<257>(xreq_out, xreq, "xqb");
  fill<256>(rd, "rd");
  for (const auto &x : words<8>("wr")) wb.write((wresp_t)x.to_uint64());
  sb_rw(xreq, xrsp, ra, rd, wa, wd, wb);
  expect<257>(xrsp, "xrsp");
  expect<64>(ra, "ra");
  expect<64>(wa, "wa");
  expect<256>(wd, "wd");
  return g_bad;
}
