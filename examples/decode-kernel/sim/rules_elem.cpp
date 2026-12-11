// The kernel's rule-vector mode for the five activation quantisers (framework
// docs/system-check.md, "The rounding rule at exact halves"): dk-elem's d_quant task
// (quant_task, vendored at the pin, compiled unchanged) is run as a task, on its own
// streams, with QUANT commands per site and layer whose vectors hold the exact halves
// k + 1/2 (k = 0 .. 254) and, last, 255.0. The task then finds the range 0 .. 255, so inv = 1 and
// z = 0 (checked on its S8 header), and the codes it writes are its rounding of the exact
// halves at zero point 0. Prints "<quantiser> <half> <code>" lines for sim/write_rundir.py.
//
//   rules_elem L > rules_elem.txt        (L: the configuration's layers)
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "dk_elem.h"
#include "d_quant.h"

static fb_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

int main(int argc, char **argv) {
  const int layers = argc > 1 ? atoi(argv[1]) : 1;
  const char *name[5] = {"attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant",
                         "head_in_quant"};
  const int n = N_MAX < 256 ? N_MAX : 256;  // a frame: n - 1 halves and the 255.0
  for (int site = 0; site < 5; site++)
    for (int l = 0; l < (site == 4 ? 1 : layers); l++)
      for (int at = 0; at < 255; at += n - 1) {
        hls::stream<cmd_t> cmd;
        hls::stream<done_t> done;
        hls::stream<vec_t> nq, aq, mh;
        hls::stream<xq_t> xq, pr_tap;
        hls::stream<xs_t> xs;
        cmd_t c = 0;
        c(7, 0) = OP_QUANT;
        c(23, 16) = l;
        c(95, 64) = site;
        c(127, 96) = n;
        cmd.write(c);
        cmd_t e = 0;
        e(7, 0) = OP_END;
        cmd.write(e);
        hls::stream<vec_t> &in = site == 1 ? aq : site == 3 ? mh : nq;
        for (int wi = 0; wi < n / W_E; wi++) {
          vec_t w = 0;
          for (int i = 0; i < W_E; i++) {
            const int k = wi * W_E + i;
            w(32 * i + 31, 32 * i) =
                bits(k == n - 1 ? 255.0f : at + k < 255 ? (float)(at + k) + 0.5f : 0.0f);
          }
          w[VEC_W] = wi == n / W_E - 1;
          in.write(w);
        }
        quant_task(cmd, done, nq, aq, mh, xq, xs, pr_tap);
        const done_t t = done.read();
        const xq_t h = xq.read();
        if ((unsigned)t(79, 72) != 0 || (unsigned)h(39, 32) != 0) {
          fprintf(stderr, "rules_elem: site %d status %u z %u (want 0, 0)\n", site,
                  (unsigned)t(79, 72), (unsigned)h(39, 32));
          return 1;
        }
        for (int wi = 0; wi < n / CODES_PER_WORD; wi++) {
          const xq_t w = xq.read();
          for (int i = 0; i < CODES_PER_WORD; i++) {
            const int k = wi * CODES_PER_WORD + i;
            if (k < n - 1 && at + k < 255)
              printf("%s %.1f %u\n", name[site], at + k + 0.5, (unsigned)w(8 * i + 7, 8 * i));
          }
        }
      }
  return 0;
}
