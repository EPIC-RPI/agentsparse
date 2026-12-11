// d_quant: the five per-token activation quantisers in one task (kernel contract 1.2, C24,
// 6.1 act_quant, S8 and S9 words; emulator act_quant and DkEmulator._act).
#ifndef D_QUANT_H
#define D_QUANT_H
#include "dk_own.h"

#define UNIT_QUANT 4
#define OP_QUANT 1
#define XQ_MAGIC 0x58510001u
#define CODES_PER_WORD 32  // one-byte codes in a 256-bit xq data word (S8)
#define F_255 0x437F0000u  // f32(255), f32(15) and f32(1/255), f32(1/15) (P4)
#define F_15 0x41700000u
#define F_RCP_255 0x3B808081u
#define F_RCP_15 0x3D888889u
#define KEY_PZERO 0x80000000u  // f_key(+0.0)

// Stage:      quant_ok
// Function:   Whether d_quant accepts a command: QUANT with site (arg0) at most 4 and n
//             (arg1) a multiple of 64 in [64, N_MAX]; any other is refused (status 7).
// Golden:     model/dk_elem.py::quant_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: N_MAX
static inline bool quant_ok(const cmd_s &c) {
  return c.opcode == OP_QUANT && c.arg0 <= 4 && (c.arg1 & 63) == 0 && c.arg1 >= 64 &&
         c.arg1 <= N_MAX;
}

// Stage:      quant_load
// Function:   Pass 1: reads the site's stream (sites 0, 2, 4: nq; 1: aq; 3: mh, d_had's output) to its
//             word with last, keeps the count's n elements in buf and finds their range
//             with zero: the smallest and largest monotonic key (f_key), both starting at
//             +0 (contract C17); frame when last is not on word n / W_E - 1 or the last
//             word is the stub word. The float
//             min and max are exact, so keys give the emulator's lo and hi.
// Golden:     model/dkv_emu.py::act_quant
// Latency:    n / W_E cycles plus a few
// Loops:      load_word: II=1
// Interfaces: nq [stream]: nq;
//             aq [stream]: aq;
//             mh [stream]: mh;
//             vector store [memory]: buf;
//             site and count [static]: site, n;
//             range keys [level]: lo, hi;
//             framing [level]: frame
// Parameters: W_E, N_MAX
template <typename NQ, typename AQ, typename MH>
static void quant_load(NQ &nq, AQ &aq, MH &mh,
                       byte_t site, len_t n, fb_t buf[N_MAX], fb_t &lo, fb_t &hi,
                       bool &frame) {
  const len_t words = n / W_E;
  len_t at = 0;
  bool mk = false;
  lo = KEY_PZERO;
  hi = KEY_PZERO;
load_word:
  for (len_t wi = 0;; wi++) {
    DK_PIPELINE();
    vec_t w;
    if (site == 1)
      w = aq.read();
    else if (site == 3)
      w = mh.read();
    else
      w = nq.read();
    if (wi < words) {
      fb_t wlo = KEY_PZERO, whi = KEY_PZERO;
      for (int l = 0; l < W_E; l++) {
        HLS_UNROLL();
        const fb_t x = lane_get(w, l);
        buf[wi * W_E + l] = x;
        const fb_t k = f_key(x);
        wlo = k < wlo ? k : wlo;
        whi = k > whi ? k : whi;
      }
      lo = wlo < lo ? wlo : lo;
      hi = whi > hi ? whi : hi;
    }
    if (vec_last(w)) {
      at = wi;
      mk = vec_stub(w);
      break;
    }
  }
  frame = frame_bad(at, words) || mk;
}

// Stage:      quant_params
// Function:   rg = hi - lo; rg = 0: inv = 0, z = 0, s = 0 (C17); else inv = f32(2^b - 1) *
//             recip(rg), z = clamp(rne(-lo * inv), 0, 2^b - 1), s = rg * f32(1/(2^b - 1)),
//             each flushed (contract 6.1 act_quant); bad when rg, inv or -lo * inv is
//             non-finite (the emulator raises there).
// Golden:     model/dkv_emu.py::act_quant
// Latency:    a subtracter, recip_own (about 30 cycles) and two multipliers
// Interfaces: range keys [level]: lo_k, hi_k;
//             mode [static]: a4;
//             results [level]: inv, z, s;
//             non-finite [level]: bad
// Parameters: none
static void quant_params(fb_t lo_k, fb_t hi_k, bool a4, fb_t &inv, byte_t &z, fb_t &s,
                         bool &bad) {
  const fb_t lo = key_bits(lo_k), hi = key_bits(hi_k);
  const byte_t qmax = a4 ? 15 : 255;
  const fb_t rg = fsub_z(hi, lo);
  inv = 0;
  z = 0;
  s = 0;
  bad = f_nf(rg);
  if ((rg & ~F_SIGN) == 0 || bad) return;
  inv = fmul_z(a4 ? (fb_t)F_15 : (fb_t)F_255, recip_own(rg));
  const fb_t zl = fmul_z(lo ^ F_SIGN, inv);
  bad = f_nf(inv) || f_nf(zl);
  const HLS_INT(12) zr = rne_own(zl);
  z = zr < 0 ? (byte_t)0 : zr > (HLS_INT(12))qmax ? qmax : (byte_t)zr;
  s = fmul_z(rg, a4 ? (fb_t)F_RCP_15 : (fb_t)F_RCP_255);
}

// Stage:      quant_head
// Function:   The S8 header word: [31:0] s_x, [39:32] z, [40] a4, [63:48] site,
//             [95:64] n, [127:96] magic 0x58510001, rest 0; last 0.
// Golden:     model/dkv_pack.py::xq_words
// Latency:    combinational
// Interfaces: fields [level]: s, z, a4, site, n;
//             word [level]: return
// Parameters: none
static inline xq_t quant_head(fb_t s, byte_t z, bool a4, byte_t site, len_t n) {
  xq_t w = 0;
  w(31, 0) = s;
  w(39, 32) = z;
  w[40] = a4;
  w(63, 48) = (HLS_UINT(16))site;
  w(95, 64) = n;
  w(127, 96) = (len_t)XQ_MAGIC;
  return w;
}

// Stage:      quant_codes
// Function:   Pass 2: code = clamp(rne(ftz(x * inv)) + z, 0, 2^b - 1) per element (the
//             zero point added after rounding, as the emulator's _act), 32 codes a word
//             (code c at bits 8 (c % 32)), shifted in W_E codes a trip; each full word
//             to xq and, with PROBE, to pr_tap; last on the final word; bad when any
//             x * inv is non-finite (kept as a guard: with a finite range every x lies in
//             it and |x * inv| is at most about 2^b, and a non-finite x makes the range
//             non-finite, which quant_params reports before the header).
// Golden:     model/dk_elem.py::act_codes
// Latency:    n / W_E cycles plus the multiplier depth
// Loops:      code_chunk: II=1
// Interfaces: xq [stream]: xq;
//             pr_tap [stream]: pr_tap;
//             vector store [memory]: buf;
//             settings [static]: n, inv, z, a4, probe;
//             non-finite [level]: bad
// Parameters: W_E, N_MAX
template <typename XQ, typename PR_TAP>
static void quant_codes(XQ &xq, PR_TAP &pr_tap, const fb_t buf[N_MAX],
                        len_t n, fb_t inv, byte_t z, bool a4, bool probe, bool &bad) {
  const len_t chunks = n / W_E;
  const HLS_INT(12) qmax = a4 ? 15 : 255;
  HLS_UINT(XQ_W) acc = 0;
  bool nf = false;
code_chunk:
  for (len_t ci = 0; ci < chunks; ci++) {
    DK_PIPELINE();
    HLS_UINT(8 * W_E) part = 0;
    bool nfc = false;
    for (int l = 0; l < W_E; l++) {
      HLS_UNROLL();
      const fb_t v = fmul_z(buf[ci * W_E + l], inv);
      nfc = nfc | f_nf(v);
      const HLS_INT(12) r = rne_own(v) + (HLS_INT(12))z;
      const byte_t code = r < 0 ? (byte_t)0 : r > qmax ? (byte_t)qmax : (byte_t)r;
      part(8 * l + 7, 8 * l) = code;
    }
    nf = nf | nfc;
    acc = (acc >> (8 * W_E)) | ((HLS_UINT(XQ_W))part << (XQ_W - 8 * W_E));
    if ((ci & (CODES_PER_WORD / W_E - 1)) == CODES_PER_WORD / W_E - 1) {
      xq_t w = acc;
      w[XQ_W] = ci == chunks - 1;
      xq.write(w);
      if (probe) pr_tap.write(w);
    }
  }
  bad = bad | nf;
}

// Stage:      quant_stubs
// Function:   The stub frames of a QUANT that does no work (kernel contract 3.2, Stubs):
//             on xq a header word with n = 0 and last (a4 and site the command's), on xs
//             the word with bit 63 set, and the xq stub on pr_tap with PROBE.
// Golden:     model/dk_elem.py::quant_task
// Latency:    combinational (three writes)
// Interfaces: xq [stream]: xq;
//             xs [stream]: xs;
//             pr_tap [stream]: pr_tap;
//             probe [static]: probe
// Parameters: none
template <typename XQ, typename XS, typename PR_TAP>
static void quant_stubs(XQ &xq, XS &xs, PR_TAP &pr_tap,
                        bool probe, bool a4, byte_t site) {
  xq_t h = quant_head(0, 0, a4, site, 0);
  h[XQ_W] = 1;
  xq.write(h);
  xs.write((xs_t)1 << 63);
  if (probe) pr_tap.write(h);
}

// Stage:      quant_task
// Function:   The task: one command at a time until END; QUANT reads the vector, writes
//             the S8 frame (header, codes) and the S9 word (s_x, z, site), the frame to
//             pr_tap with PROBE, and answers 0; a stub input (8) and a non-finite range
//             (3) give the stubs; a refused QUANT reads its site's frame to last (a site
//             above 4 names none) and writes the stubs (7); another opcode reads and
//             writes nothing (7); END answers with the number of commands before it.
// Golden:     model/dk_elem.py::quant_task
// Latency:    per QUANT: 2 n / W_E plus about 60 cycles
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             nq [stream]: nq;
//             aq [stream]: aq;
//             mh [stream]: mh;
//             xq [stream]: xq;
//             xs [stream]: xs;
//             pr_tap [stream]: pr_tap
// Parameters: N_MAX
template <typename CMD, typename DONE, typename NQ, typename AQ, typename MH, typename XQ, typename XS, typename PR_TAP>
static void quant_task(CMD &cmd, DONE &done,
                       NQ &nq, AQ &aq, MH &mh,
                       XQ &xq, XS &xs,
                       PR_TAP &pr_tap) {
  fb_t buf[N_MAX];
  DK_BANK(buf);
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_QUANT, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool probe = (c.flags & FLAG_PROBE) != 0;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (quant_ok(c) && !vd) {
      bool bad = false, frame = false;
      const bool a4 = (c.flags & FLAG_A4) != 0;
      const byte_t site = (byte_t)c.arg0;
      fb_t lo, hi, inv, s;
      byte_t z;
      quant_load(nq, aq, mh, site, c.arg1, buf, lo, hi, frame);
      if (!frame) quant_params(lo, hi, a4, inv, z, s, bad);
      if (frame || bad) {  // a stub input, or a non-finite range: known before the header
        quant_stubs(xq, xs, pr_tap, probe, (c.flags & FLAG_A4) != 0, (byte_t)c.arg0);
      } else {
        const xq_t head = quant_head(s, z, a4, site, c.arg1);
        xq.write(head);
        if (probe) pr_tap.write(head);  // S30 as K 3.8: header, codes
        xs.write(((xs_t)site << 40) | ((xs_t)z << 32) | (xs_t)s);
        quant_codes(xq, pr_tap, buf, c.arg1, inv, z, a4, probe, bad);
      }
      st = status_of(frame, bad);
    } else if (c.opcode == OP_QUANT) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      if (c.arg0 == 1)
        drain_vec(aq);
      else if (c.arg0 == 3)
        drain_vec(mh);
      else if (c.arg0 <= 4)
        drain_vec(nq);
      quant_stubs(xq, xs, pr_tap, probe, (c.flags & FLAG_A4) != 0, (byte_t)c.arg0);
    }
    done.write(done_word(c, UNIT_QUANT, st, 0));
  }
}
#endif
