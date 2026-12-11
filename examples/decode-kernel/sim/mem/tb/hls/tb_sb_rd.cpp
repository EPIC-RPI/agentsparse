// C testbench of sba's split master (G3): one golden case of model/gen_vectors.py through
// the arbiter's Vitis top, then the server's on the arbiter's own tagged requests: every
// client's requests waiting beforehand (the golden serves them round-robin from client 0,
// as the arbiter grants with every request waiting) and the server's golden answers on the
// link; the clients' answers, the tagged requests, the server's answers and its read
// addresses against the golden (the mux's words where the mux has the stream).
#include "tb_mem.h"

// the words of `from` (a task's output) against golden stream `s`, each also into `to`
template <int W, class S>
static void relay(S &from, S &to, const char *s) {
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

int tb_sb_rd(const std::string &dir) {
  hls::stream<sbw_t> req[SB_CLIENTS], rsp[SB_CLIENTS], xrsp_in, xrsp;
  hls::stream<sbqa_t> xreq_out, xreq;
  hls::stream<baddr_t> ra;
  hls::stream<beat_t> rd;
  fill<257>(req[0], "req0");
  fill<257>(req[1], "req1");
  fill<257>(req[2], "req2");
  fill<257>(xrsp_in, "xrsp");
  sb_arb_rd(req, rsp, xreq_out, xrsp_in);
  expect<257>(rsp[0], "rsp0");
  expect<257>(rsp[1], "rsp1");
  expect<257>(rsp[2], "rsp2");
  relay<52>(xreq_out, xreq, "xqa");
  fill<256>(rd, "rd");
  sb_rd(xreq, xrsp, ra, rd);
  expect<257>(xrsp, "xrsp");
  expect<64>(ra, "ra");
  return g_bad;
}
