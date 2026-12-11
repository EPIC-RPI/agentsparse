// d_hadq / d_hadqf, the edges and the tasks: the input conversion (static or block
// exponent), the fused quantiser output (d_hadq) or the float S38 output (d_hadqf), the
// dataflow regions and the command loops. The transform's stages: d_hadq.h.
#ifndef D_HADQ_IO_H
#define D_HADQ_IO_H
#include "d_hadq.h"

// Stage:      hq_flags
// Function:   The frame's verdict word: [0] good, [1] non-finite input, [2] saturated,
//             [15:4] F.
// Golden:     model/dk_hadq.py::transform
// Latency:    combinational
// Interfaces: fields [level]: good, nf, sat, f;
//             word [level]: return
// Parameters: none
static inline hfl_t hq_flags(bool good, bool nf, bool sat, hf_t f) {
  hfl_t w = 0;
  w[0] = good;
  w[1] = nf;
  w[2] = sat;
  w(15, 4) = (HLS_UINT(12))f;
  return w;
}

// Stage:      hq_conv
// Function:   HQ_LC binary32 lanes (the low lanes of held) to a chunk of HQ_W-bit lanes
//             (hq_fix); nf when a lane is non-finite, sat when one saturated.
// Golden:     model/dk_hadq.py::to_fixed
// Latency:    combinational (HQ_LC converters)
// Interfaces: lanes [level]: held, f;
//             flags [level]: nf, sat;
//             chunk [level]: return
// Parameters: HQ_SHARE, HQ_W
static hq_c<HQ_W> hq_conv(const HLS_UINT(32 * HQ_LC) & held, hf_t f, bool &nf, bool &sat) {
  hq_c<HQ_W> c = 0;
  bool n = false, s = false;
  for (int l = 0; l < HQ_LC; l++) {
    HLS_UNROLL();
    const fb_t u = held(32 * l + 31, 32 * l);
    bool sl = false;
    c(HQ_W * l + HQ_W - 1, HQ_W * l) = (HLS_UINT(HQ_W))hq_fix(u, f, sl);
    n = n | (u(30, 23) == 255);
    s = s | sl;
  }
  nf = n;
  sat = s;
  return c;
}

#if HQ_MODE == 0
// Stage:      hq_in
// Function:   Static scale: mq to its word with last, each of the count's nw words on to
//             the stages as HQ_SHARE converted chunks (hq_conv at 2^f), low lanes first
//             (zeros for the words a frame that ends early does not have); the verdict
//             word to fl after the last chunk: good false when last comes early, is
//             missing on word nw - 1 (the rest is then read and dropped) or sits on the
//             stub word.
// Golden:     model/dk_hadq.py::transform
// Latency:    nw HQ_SHARE cycles (longer when the words arrive slower)
// Loops:      hq_iw: II=1
// Interfaces: mq [stream]: mq;
//             chunks [stream]: out;
//             verdict [stream]: fl;
//             settings [static]: nw, f
// Parameters: W_E, HQ_SHARE
template <typename MQ, typename OUT, typename FL>
static void hq_in(MQ &mq, OUT &out, FL &fl, hw_t nw, hf_t f) {
  bool ended = false, good = true, nf = false, sat = false;
  HLS_UINT(VEC_W) held = 0;
hq_iw:
  for (hw_t t = 0; t < (hw_t)(nw * HQ_SHARE); t++) {
    DK_PIPELINE();
    if ((t & (hw_t)(HQ_SHARE - 1)) == 0) {
      held = 0;
      if (!ended) {
        const vec_t w = mq.read();
        ended = vec_last(w);
        held = w(VEC_W - 1, 0);
        const bool fin = t == (hw_t)((nw - 1) * HQ_SHARE);
        if (ended != fin || (ended && vec_stub(w))) good = false;
      }
    }
    bool nc = false, sc = false;
    out.write(hq_conv(held(32 * HQ_LC - 1, 0), f, nc, sc));
    nf = nf | nc;
    sat = sat | sc;
#if HQ_SHARE > 1
    held = held >> (32 * HQ_LC);
#endif
  }
  fl.write(hq_flags(good, nf, sat, f));
  if (!ended) drain_vec(mq);  // the count's words came without last
}
#else
// Stage:      hq_load
// Function:   Block scale, pass 1: mq to its word with last, the count's nw words kept in
//             buf (word wi's chunk j in bank j, row wi), the largest biased exponent of
//             their lanes in emax; got = the words kept; good as hq_in's verdict.
// Golden:     model/dk_hadq.py::scale_exp
// Latency:    nw cycles
// Loops:      hq_lw: II=1
// Interfaces: mq [stream]: mq;
//             frame store [memory]: buf;
//             count [static]: nw;
//             results [level]: emax, got, good
// Parameters: W_E, HQ_SHARE
template <typename MQ>
static void hq_load(MQ &mq, HLS_UINT(32 * HQ_LC) buf[HQ_SHARE][HQ_ROWS], hw_t nw,
                    HLS_UINT(8) & emax, hw_t &got, bool &good) {
  bool ended = false, ok = true;
  HLS_UINT(8) em = 0;
  hw_t k = 0;
hq_lw:
  for (hw_t wi = 0; wi < nw; wi++) {
    DK_PIPELINE();
    if (!ended) {
      const vec_t w = mq.read();
      ended = vec_last(w);
      if (ended != (wi == nw - 1) || (ended && vec_stub(w))) ok = false;
      for (int j = 0; j < HQ_SHARE; j++) {
        HLS_UNROLL();
        buf[j][wi] = w(32 * HQ_LC * (j + 1) - 1, 32 * HQ_LC * j);
      }
      for (int l = 0; l < W_E; l++) {
        HLS_UNROLL();
        const HLS_UINT(8) e = w(32 * l + 30, 32 * l + 23);
        em = e > em ? e : em;  // a reduction the tool may tree
      }
      k = wi + 1;
    }
  }
  if (!ended) drain_vec(mq);
  emax = em;
  got = k;
  good = ok;
}

// Stage:      hq_in
// Function:   Block scale: hq_load, then F = HQ_W + 125 - emax (0 for an all-zero frame),
//             the frame from buf as nw HQ_SHARE converted chunks (zeros past the words
//             received), then the verdict word to fl (as hq_in of the static scale).
// Golden:     model/dk_hadq.py::transform
// Latency:    nw cycles, then nw HQ_SHARE cycles
// Loops:      hq_iw: II=1
// Interfaces: mq [stream]: mq;
//             chunks [stream]: out;
//             verdict [stream]: fl;
//             settings [static]: nw, fs
// Parameters: W_E, HQ_SHARE, HQ_W
template <typename MQ, typename OUT, typename FL>
static void hq_in(MQ &mq, OUT &out, FL &fl, hw_t nw, hf_t fs) {
  // a plain local, not static: under TAPA a static array of a template stage over stream
  // types is named with the whole signature, past 255 characters, and Vitis writes no file
  // for it (dk-seq a framework limitation noted by the study; its first TAPA build of d_hadq, 2026-11-28)
  HLS_UINT(32 * HQ_LC) buf[HQ_SHARE][HQ_ROWS];
  DK_ROWS(buf);
  HLS_UINT(8) emax;
  hw_t got;
  bool good, sat = false;
  hq_load(mq, buf, nw, emax, got, good);
  const hf_t f = emax == 0 ? (hf_t)0 : (hf_t)(HQ_W + 125 - (int32_t)emax);
hq_iw:
  for (hw_t t = 0; t < (hw_t)(nw * HQ_SHARE); t++) {
    DK_PIPELINE();
    const hw_t row = t / HQ_SHARE;
    const HLS_UINT(32 * HQ_LC) held = row < got ? buf[t % HQ_SHARE][row] : (HLS_UINT(32 * HQ_LC))0;
    bool nc = false, sc = false;
    out.write(hq_conv(held, f, nc, sc));
    sat = sat | sc;
  }
  fl.write(hq_flags(good, emax == 255, sat, f));
}
#endif

// Stage:      hq_shifts
// Function:   The stages of an n-point transform that floor (popcount of HQ_SHIFT & (n -
//             1)): Fq = F + this is the output's fraction bits.
// Golden:     model/dk_hadq.py::fq_of
// Latency:    combinational
// Interfaces: count [level]: n;
//             shifts [level]: return
// Parameters: HQ_SHIFT, HAD_LOG_N
static inline HLS_UINT(4) hq_shifts(len_t n) {
  HLS_UINT(4) c = 0;
  const len_t m = n - 1;
  for (int b = 0; b < HAD_LOG_N; b++) {
    HLS_UNROLL();
    c += (((HQ_SHIFT >> b) & 1) != 0 && m[b] == 1) ? 1 : 0;
  }
  return c;
}

// Stage:      hq_i2fs
// Function:   y 2^-fq as binary32: |y| normalised (leading-zero count), rounded to 24 bits
//             to nearest even, the exponent lowered by fq; below 2^-126 the zero of y's
//             sign (a flush), above the range infinity with nf; y = 0 gives +0.
// Golden:     model/dk_hadq.py::i2f_scaled
// Latency:    combinational (a leading-zero count, a shifter, an incrementer)
// Interfaces: value [level]: y, fq;
//             non-finite [level]: nf;
//             bits [level]: return
// Parameters: none
template <int WD>
static fb_t hq_i2fs(const HLS_INT(WD) & y, hf_t fq, bool &nf) {
  const int32_t WX = hq_max(WD, 26);
  const bool neg = y < 0;
  const HLS_UINT(WX) mag = neg ? (HLS_UINT(WX))(-(HLS_INT(WD + 1))y) : (HLS_UINT(WX))y;
  const int32_t lz = mag.countLeadingZeros();
  const HLS_UINT(WX) nm = mag << lz;
  const HLS_UINT(24) mh = nm(WX - 1, WX - 24);
  const bool up = nm[WX - 25] == 1 && (nm(WX - 26, 0) != 0 || mh[0] == 1);
  const HLS_UINT(25) mant = (HLS_UINT(25))mh + (up ? 1 : 0);
  const bool carry = mant[24] == 1;
  const HLS_INT(16) e = (HLS_INT(16))(127 + (WX - 1) - lz + (carry ? 1 : 0)) - fq;
  const fb_t sg = neg ? (fb_t)F_SIGN : (fb_t)0;
  nf = mag != 0 && e > 254;
  if (mag == 0) return 0;
  if (e < 1) return sg;
  if (e > 254) return sg | (fb_t)F_INF;
  return sg | ((fb_t)(HLS_UINT(8))e << 23) | (carry ? (fb_t)0 : (fb_t)mant(22, 0));
}

// Stage:      hq_qload
// Function:   The fused output, pass 1: the transform's nc chunks into ybuf (chunk t in
//             bank t mod HQ_SHARE, row t / HQ_SHARE: a row of the banks is a word of W_E
//             lanes) and their range with zero, lo = min(min y, 0), hi = max(max y, 0).
// Golden:     model/dk_hadq.py::fused_codes
// Latency:    nc cycles
// Loops:      hq_yl: II=1
// Interfaces: chunks [stream]: in;
//             output store [memory]: ybuf;
//             count [static]: nc;
//             range [level]: lo, hi
// Parameters: HQ_SHARE
template <typename IN>
static void hq_qload(IN &in, hq_c<HQ_WY> ybuf[HQ_SHARE][HQ_ROWS], hw_t nc,
                     HLS_INT(HQ_WY) & lo, HLS_INT(HQ_WY) & hi) {
  HLS_INT(HQ_WY) l = 0, h = 0;
hq_yl:
  for (hw_t t = 0; t < nc; t++) {
    DK_PIPELINE();
    const hq_c<HQ_WY> c = in.read();
    ybuf[t % HQ_SHARE][t / HQ_SHARE] = c;
    HLS_INT(HQ_WY) cl = 0, ch = 0;
    for (int k = 0; k < HQ_LC; k++) {
      HLS_UNROLL();
      const HLS_INT(HQ_WY) v = hq_lane<HQ_WY>(c, k);
      cl = v < cl ? v : cl;
      ch = v > ch ? v : ch;
    }
    l = cl < l ? cl : l;
    h = ch > h ? ch : h;
  }
  lo = l;
  hi = h;
}

// Stage:      hq_qparams
// Function:   The quantiser's constants from the range: R = hi - lo; R = 0: m = 0, z = 0,
//             s = 0. Else L = bitlength R, k = L + HQ_MQ, m = floor(q 2^(k+1) / R + 1)
//             / 2 (q = 2^b - 1; restoring division of q 2^(HQ_MQ + 1 + HQ_WR) by R
//             normalised), z = clamp(rnd(-lo m), 0, q) (rnd: floor(v / 2^k + 1/2)), s =
//             fmul(fmul(i2f_scaled(R, fq), had_inv(n)), f32(1 / q)); bad when s's chain is
//             non-finite.
// Golden:     model/dk_hadq.py::fused_codes
// Latency:    HQ_MQ + 1 + HQ_WR division steps plus two multipliers
// Loops:      hq_div: II=1
// Interfaces: range [level]: lo, hi;
//             settings [static]: a4, n, fq;
//             constants [level]: m, k, z, s;
//             non-finite [level]: bad
// Parameters: HQ_MQ, HQ_W, HQ_SHIFT
static void hq_qparams(HLS_INT(HQ_WY) lo, HLS_INT(HQ_WY) hi, bool a4, len_t n, hf_t fq,
                       HLS_UINT(HQ_MW) & m, HLS_UINT(7) & k, byte_t &z, fb_t &s, bool &bad) {
  const HLS_UINT(HQ_WR) r = (HLS_UINT(HQ_WR))((HLS_INT(HQ_WR + 1))hi - lo);
  const HLS_UINT(9) qmax = a4 ? 15 : 255;
  m = 0;
  k = 1;
  z = 0;
  s = 0;
  bad = false;
  if (r == 0) return;
  const int32_t lz = r.countLeadingZeros();
  const HLS_UINT(HQ_WR) rn = r << lz;
  k = (HLS_UINT(7))(HQ_WR - lz + HQ_MQ);
  HLS_UINT(HQ_WR + 1) rem = qmax;
  HLS_UINT(HQ_MW + 1) q = 0;
hq_div:
  for (int i = 0; i < HQ_MQ + 1 + HQ_WR; i++) {
    DK_PIPELINE_REC();
    const HLS_UINT(HQ_WR + 1) r2 = rem << 1;
    const bool ge = r2 >= rn;
    rem = ge ? (HLS_UINT(HQ_WR + 1))(r2 - rn) : r2;
    q = (q << 1) | (HLS_UINT(HQ_MW + 1))(ge ? 1 : 0);
  }
  m = (HLS_UINT(HQ_MW))((q + 1) >> 1);
  const HLS_INT(HQ_WY + HQ_MW + 2) pz = (HLS_INT(HQ_WY + 2))(-(HLS_INT(HQ_WY + 1))lo) *
                                         (HLS_INT(HQ_MW + 1))m;
  const HLS_INT(12) hz = (HLS_INT(12))(pz >> (k - 1));
  const HLS_INT(12) rz = (hz + 1) >> 1;
  z = rz < 0 ? (byte_t)0 : rz > (HLS_INT(12))qmax ? (byte_t)qmax : (byte_t)rz;
  bool n1 = false;
  const fb_t t = hq_i2fs<HQ_WR + 1>((HLS_INT(HQ_WR + 1))r, fq, n1);
  const fb_t rg = fmul_z(t, (fb_t)HAD_NORM_TAB[31 - n.countLeadingZeros()]);
  s = fmul_z(rg, a4 ? (fb_t)F_RCP_15 : (fb_t)F_RCP_255);
  bad = n1 || f_nf(rg) || f_nf(s);
}

// Stage:      hq_qcodes
// Function:   The fused output, pass 2: per element code = clamp(rnd(y m) + z, 0, 2^b - 1)
//             (rnd(v) = floor(v / 2^k + 1/2) = (floor(v / 2^(k-1)) + 1) >> 1: the product
//             is shifted by k - 1 and its low 12 bits kept, as |y m / 2^k| < 512; DEFECT 6
//             floors instead), W_E codes a trip from one row of the banks, 32 codes a word
//             (code c at bits 8 (c % 32)); each full word to xq and, with probe, pr_tap;
//             last on the final word.
// Golden:     model/dk_hadq.py::fused_codes
// Latency:    n / W_E cycles plus the multiplier depth
// Loops:      hq_cw: II=1
// Interfaces: xq [stream]: xq;
//             pr_tap [stream]: pr_tap;
//             output store [memory]: ybuf;
//             settings [static]: n, m, k, z, a4, probe
// Parameters: W_E, HQ_SHARE, HQ_MQ, DEFECT
template <typename XQ, typename PR>
static void hq_qcodes(XQ &xq, PR &pr_tap, const hq_c<HQ_WY> ybuf[HQ_SHARE][HQ_ROWS], len_t n,
                      HLS_UINT(HQ_MW) m, HLS_UINT(7) k, byte_t z, bool a4, bool probe) {
  const len_t words = n / W_E;
  const HLS_INT(12) qmax = a4 ? 15 : 255;
  const HLS_INT(HQ_MW + 1) ms = m;
  HLS_UINT(XQ_W) acc = 0;
hq_cw:
  for (len_t ci = 0; ci < words; ci++) {
    DK_PIPELINE();
    HLS_UINT(8 * W_E) part = 0;
    for (int j = 0; j < HQ_SHARE; j++) {
      HLS_UNROLL();
      const hq_c<HQ_WY> c = ybuf[j][ci];
      for (int l = 0; l < HQ_LC; l++) {
        HLS_UNROLL();
        const HLS_INT(HQ_WY + HQ_MW + 1) p = hq_lane<HQ_WY>(c, l) * ms;
        const HLS_INT(12) h = (HLS_INT(12))(p >> (k - 1));
        const HLS_INT(12) r = (DEFECT == 6 ? h : (HLS_INT(12))(h + 1)) >> 1;
        const HLS_INT(12) v = r + (HLS_INT(12))z;
        const byte_t code = v < 0 ? (byte_t)0 : v > qmax ? (byte_t)qmax : (byte_t)v;
        part(8 * (j * HQ_LC + l) + 7, 8 * (j * HQ_LC + l)) = code;
      }
    }
    acc = (acc >> (8 * W_E)) | ((HLS_UINT(XQ_W))part << (XQ_W - 8 * W_E));
    if ((ci & (CODES_PER_WORD / W_E - 1)) == CODES_PER_WORD / W_E - 1) {
      xq_t w = acc;
      w[XQ_W] = ci == words - 1;
      xq.write(w);
      if (probe) pr_tap.write(w);
    }
  }
}

// Stage:      hq_qsink
// Function:   The fused output of one HADQ: hq_qload, then the verdict word, then either
//             the stubs (a misframed frame: 8; a non-finite input or scale: 3) or the S8
//             header, the S9 word and hq_qcodes, with qparams' constants (fq = F + the
//             stages that floor).
// Golden:     model/dk_hadq.py::hadq_task
// Latency:    nc cycles, the division, n / W_E cycles
// Interfaces: chunks [stream]: in;
//             verdict [stream]: fl;
//             xq [stream]: xq;
//             xs [stream]: xs;
//             pr_tap [stream]: pr_tap;
//             settings [static]: n, nc, a4, probe;
//             status [level]: st, sat
// Parameters: HQ_SHARE
template <typename IN, typename FL, typename XQ, typename XS, typename PR>
static void hq_qsink(IN &in, FL &fl, XQ &xq, XS &xs, PR &pr_tap, len_t n, hw_t nc, bool a4,
                     bool probe, byte_t &st, bool &sat) {
  // a plain local, not static: under TAPA a static array of a template stage over stream
  // types is named with the whole signature, past 255 characters, and Vitis writes no file
  // for it (dk-seq a framework limitation noted by the study; its first TAPA build of d_hadq, 2026-11-28)
  hq_c<HQ_WY> ybuf[HQ_SHARE][HQ_ROWS];
  DK_ROWS(ybuf);
  HLS_INT(HQ_WY) lo, hi;
  hq_qload(in, ybuf, nc, lo, hi);
  const hfl_t v = fl.read();
  const bool good = v[0] == 1, nfi = v[1] == 1;
  const hf_t fq = (hf_t)(HLS_INT(12))v(15, 4) + (hf_t)hq_shifts(n);
  HLS_UINT(HQ_MW) m = 0;
  HLS_UINT(7) k = 1;
  byte_t z = 0;
  fb_t s = 0;
  bool bad = false;
  if (good && !nfi) hq_qparams(lo, hi, a4, n, fq, m, k, z, s, bad);
  if (!good || nfi || bad) {
    quant_stubs(xq, xs, pr_tap, probe, a4, HQ_SITE);
  } else {
    const xq_t head = quant_head(s, z, a4, HQ_SITE, n);
    xq.write(head);
    if (probe) pr_tap.write(head);
    xs.write(((xs_t)HQ_SITE << 40) | ((xs_t)z << 32) | (xs_t)s);
    hq_qcodes(xq, pr_tap, ybuf, n, m, k, z, a4, probe);
  }
  st = !good ? (byte_t)ST_FRAME : (nfi || bad) ? (byte_t)ST_NONFINITE : (byte_t)ST_OK;
  sat = v[2] == 1;
}

// Stage:      hq_fout
// Function:   The float output (d_hadqf): the verdict word first, then per lane
//             fmul(hq_i2fs(y, fq), had_inv(n)), HQ_SHARE chunks shifted into each word of
//             mh, last on the final word, the final one the stub word after a non-finite
//             input or result (3); with the verdict's good false the chunks are dropped
//             and the one-word stub is written instead (8).
// Golden:     model/dk_hadq.py::hadqf_task
// Latency:    nw HQ_SHARE cycles plus the converter's and multiplier's depth
// Loops:      hq_ow: II=1
// Interfaces: chunks [stream]: in;
//             verdict [stream]: fl;
//             mh [stream]: mh;
//             settings [static]: n, nw;
//             status [level]: st, sat
// Parameters: W_E, HQ_SHARE
template <typename IN, typename FL, typename MH>
static void hq_fout(IN &in, FL &fl, MH &mh, len_t n, hw_t nw, byte_t &st, bool &sat) {
  const hfl_t v = fl.read();
  const bool good = v[0] == 1;
  bool nf = v[1] == 1;
  const hf_t fq = (hf_t)(HLS_INT(12))v(15, 4) + (hf_t)hq_shifts(n);
  const fb_t cn = HAD_NORM_TAB[31 - n.countLeadingZeros()];
  HLS_UINT(VEC_W) acc = 0;
  const hw_t nc = (hw_t)(nw * HQ_SHARE);
hq_ow:
  for (hw_t t = 0; t < nc; t++) {
    DK_PIPELINE();
    const hq_c<HQ_WY> c = in.read();
    HLS_UINT(32 * HQ_LC) o = 0;
    bool nfc = false;
    for (int l = 0; l < HQ_LC; l++) {
      HLS_UNROLL();
      bool n1 = false;
      const fb_t r = fmul_z(hq_i2fs<HQ_WY>(hq_lane<HQ_WY>(c, l), fq, n1), cn);
      nfc = nfc | n1 | f_nf(r);
      o(32 * l + 31, 32 * l) = r;
    }
    nf = nf | nfc;
#if HQ_SHARE > 1
    acc = (acc >> (32 * HQ_LC)) | ((HLS_UINT(VEC_W))o << (VEC_W - 32 * HQ_LC));
#else
    acc = o;
#endif
    if ((t & (hw_t)(HQ_SHARE - 1)) == (hw_t)(HQ_SHARE - 1)) {
      const bool fin = t == (hw_t)(nc - 1);
      vec_t w = acc;
      w[VEC_W] = fin;
      if (good) mh.write(fin && nf ? stub_vec() : w);
    }
  }
  if (!good) mh.write(stub_vec());
  st = !good ? (byte_t)ST_FRAME : nf ? (byte_t)ST_NONFINITE : (byte_t)ST_OK;
  sat = v[2] == 1;
}

#define HQ_TS(S) hq_c<hq_ws(HQ_LOG_C + hq_lg(S))>
#if HQ_SHARE == 1  // the stream after the widest stage (step HQ_NCMAX / 2 chunks)
#define HQ_LAST c_256
#elif HQ_SHARE == 2
#define HQ_LAST c_512
#else
#define HQ_LAST c_1024
#endif
// The channels and the transform's processes, shared by both regions (hq_stream_q,
// hq_stream_f): converted input, in-chunk stages, step 1 chunk, steps 2 .. HQ_NCMAX / 2.
#define HQ_CHANS                                                                          \
  HQ_CH(hq_c<HQ_W>, c_in) HQ_CH(hq_c<hq_ws(HQ_LOG_C - 1)>, c_cp)                         \
  HQ_CH(hq_c<hq_ws(HQ_LOG_C)>, c_1) HQ_CH(HQ_TS(2), c_2) HQ_CH(HQ_TS(4), c_4)             \
  HQ_CH(HQ_TS(8), c_8) HQ_CH(HQ_TS(16), c_16) HQ_CH(HQ_TS(32), c_32)                     \
  HQ_CH(HQ_TS(64), c_64) HQ_CH(HQ_TS(128), c_128) HQ_CH(HQ_TS(256), c_256)               \
  HQ_CH(hfl_t, fl)
#define HQ_STAGES(nc)                                                                     \
  hq_chunkp(c_in, c_cp, nc);                                                             \
  hq_x1(c_cp, c_1, nc);                                                                  \
  hq_sdf<2>(c_1, c_2, nc);                                                               \
  hq_sdf<4>(c_2, c_4, nc);                                                               \
  hq_sdf<8>(c_4, c_8, nc);                                                               \
  hq_sdf<16>(c_8, c_16, nc);                                                             \
  hq_sdf<32>(c_16, c_32, nc);                                                            \
  hq_sdf<64>(c_32, c_64, nc);                                                            \
  hq_sdf<128>(c_64, c_128, nc);                                                          \
  hq_sdf<256>(c_128, c_256, nc);
#if HQ_NCMAX >= 1024
#define HQ_CH512 HQ_CH(HQ_TS(512), c_512)
#define HQ_SDF512(nc) hq_sdf<512>(c_256, c_512, nc);
#else
#define HQ_CH512
#define HQ_SDF512(nc)
#endif
#if HQ_NCMAX >= 2048
#define HQ_CH1024 HQ_CH(HQ_TS(1024), c_1024)
#define HQ_SDF1024(nc) hq_sdf<1024>(c_512, c_1024, nc);
#else
#define HQ_CH1024
#define HQ_SDF1024(nc)
#endif

// Stage:      hq_stream_q
// Function:   One HADQ of n = nw W_E elements, fused: hq_in, the transform's stages,
//             hq_qsink, as processes joined by streams (a dataflow region).
// Golden:     model/dk_hadq.py::hadq_task
// Latency:    nw HQ_SHARE cycles of input (block scale: twice), then about 2 n / HQ_LC +
//             the division + n / W_E cycles after the last input word
// Interfaces: mq [stream]: mq;
//             xq [stream]: xq;
//             xs [stream]: xs;
//             pr_tap [stream]: pr_tap;
//             settings [static]: n, f, a4, probe;
//             status [level]: st, sat
// Parameters: W_E, HQ_SHARE
template <typename MQ, typename XQ, typename XS, typename PR>
static void hq_stream_q(MQ &mq, XQ &xq, XS &xs, PR &pr_tap, len_t n, hf_t f, bool a4,
                        bool probe, byte_t &st, bool &sat) {
  DK_DATAFLOW();
  HQ_CHANS HQ_CH512 HQ_CH1024
  const hw_t nw = (hw_t)(n / W_E);
  const hw_t nc = (hw_t)(nw * HQ_SHARE);
  hq_in(mq, c_in, fl, nw, f);
  HQ_STAGES(nc) HQ_SDF512(nc) HQ_SDF1024(nc)
  hq_qsink(HQ_LAST, fl, xq, xs, pr_tap, n, nc, a4, probe, st, sat);
}

// Stage:      hq_stream_f
// Function:   One HADQ of n = nw W_E elements, float out: hq_in, the transform's stages,
//             hq_fout (a dataflow region).
// Golden:     model/dk_hadq.py::hadqf_task
// Latency:    nw HQ_SHARE cycles of input (block scale: twice), then about n / HQ_LC
//             cycles after the last input word
// Interfaces: mq [stream]: mq;
//             mh [stream]: mh;
//             settings [static]: n, f;
//             status [level]: st, sat
// Parameters: W_E, HQ_SHARE
template <typename MQ, typename MH>
static void hq_stream_f(MQ &mq, MH &mh, len_t n, hf_t f, byte_t &st, bool &sat) {
  DK_DATAFLOW();
  HQ_CHANS HQ_CH512 HQ_CH1024
  const hw_t nw = (hw_t)(n / W_E);
  const hw_t nc = (hw_t)(nw * HQ_SHARE);
  hq_in(mq, c_in, fl, nw, f);
  HQ_STAGES(nc) HQ_SDF512(nc) HQ_SDF1024(nc)
  hq_fout(HQ_LAST, fl, mh, n, nw, st, sat);
}

// Stage:      hq_fused
// Function:   Whether a command is a QUANT of the fused site: arg0[7:0] = 3 (down_in) and
//             arg0[31:16] = 0 (arg0[15:8] is the static F); every other command is
//             d_quant's.
// Golden:     model/dk_hadq.py::is_fused
// Latency:    combinational
// Interfaces: command [level]: c;
//             fused [level]: return
// Parameters: none
static inline bool hq_fused(const cmd_s &c) {
  return c.opcode == OP_HADQ && c.arg0(7, 0) == HQ_SITE && c.arg0(31, 16) == 0;
}

// Stage:      hq_quant_cmd
// Function:   One command of d_quant's other sites, d_quant's quant_task body unchanged:
//             QUANT reads its site's vector (nq for 0, 2, 4; aq for 1), writes the S8
//             frame, the S9 word and the tap, answers 0; stub input (8) or non-finite
//             range (3): the stubs; refused (7) or void (0): the frame read to last, the
//             stubs; another opcode: nothing (7). (Site 3 never reaches here: hq_fused.)
// Golden:     model/dk_elem.py::quant_job
// Latency:    per QUANT: 2 n / W_E plus about 60 cycles
// Interfaces: nq [stream]: nq;
//             aq [stream]: aq;
//             mq [stream]: mq;
//             xq [stream]: xq;
//             xs [stream]: xs;
//             pr_tap [stream]: pr_tap;
//             vector store [memory]: buf;
//             command [static]: c;
//             status [level]: return
// Parameters: N_MAX
template <typename NQ, typename AQ, typename MQ, typename XQ, typename XS, typename PR>
static byte_t hq_quant_cmd(NQ &nq, AQ &aq, MQ &mq, XQ &xq, XS &xs, PR &pr_tap, fb_t buf[N_MAX],
                           const cmd_s &c) {
  byte_t st = ST_REFUSED;
  const bool probe = (c.flags & FLAG_PROBE) != 0;
  const bool vd = (c.flags & FLAG_VOID) != 0;
  const bool a4 = (c.flags & FLAG_A4) != 0;
  if (quant_ok(c) && !vd) {
    bool bad = false, frame = false;
    const byte_t site = (byte_t)c.arg0;
    fb_t lo, hi, inv, s;
    byte_t z;
    quant_load(nq, aq, mq, site, c.arg1, buf, lo, hi, frame);
    if (!frame) quant_params(lo, hi, a4, inv, z, s, bad);
    if (frame || bad) {
      quant_stubs(xq, xs, pr_tap, probe, a4, (byte_t)c.arg0);
    } else {
      const xq_t head = quant_head(s, z, a4, site, c.arg1);
      xq.write(head);
      if (probe) pr_tap.write(head);
      xs.write(((xs_t)site << 40) | ((xs_t)z << 32) | (xs_t)s);
      quant_codes(xq, pr_tap, buf, c.arg1, inv, z, a4, probe, bad);
    }
    st = status_of(frame, bad);
  } else if (c.opcode == OP_QUANT) {
    if (vd) st = ST_OK;
    if (c.arg0 == 1)
      drain_vec(aq);
    else if (c.arg0 <= 4)
      drain_vec(nq);
    quant_stubs(xq, xs, pr_tap, probe, a4, (byte_t)c.arg0);
  }
  return st;
}

// Stage:      hadq_task
// Function:   d_hadq: d_quant with site 3 replaced. One command at a time until END; a
//             QUANT of the fused site (hq_fused; n a power of two in [64, HAD_NMAX], F =
//             arg0[15:8]) streams mq through hq_stream_q and answers its status (0, 3, 8)
//             with the saturation flag as the value (status 0); refused or void there: mq
//             read to last, the stubs (7; void 0); every other command is d_quant's
//             (hq_quant_cmd). Done tokens as d_quant's (unit 4).
// Golden:     model/dk_hadq.py::hadq_task
// Latency:    per command: hq_stream_q's or d_quant's
// Loops:      cmd_loop: II=none (one command a trip, pipeline off)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             nq [stream]: nq;
//             aq [stream]: aq;
//             mq [stream]: mq;
//             xq [stream]: xq;
//             xs [stream]: xs;
//             pr_tap [stream]: pr_tap
// Parameters: W_E, N_MAX
template <typename CMD, typename DONE, typename NQ, typename AQ, typename MQ, typename XQ,
          typename XS, typename PR>
static void hadq_task(CMD &cmd, DONE &done, NQ &nq, AQ &aq, MQ &mq, XQ &xq, XS &xs,
                      PR &pr_tap) {
  fb_t buf[N_MAX];
  DK_BANK(buf);
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    DK_NOPIPE();
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_HADQ, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    bool sat = false;
    const bool vd = (c.flags & FLAG_VOID) != 0, a4 = (c.flags & FLAG_A4) != 0;
    const bool probe = (c.flags & FLAG_PROBE) != 0;
    if (!hq_fused(c)) {
      st = hq_quant_cmd(nq, aq, mq, xq, xs, pr_tap, buf, c);
    } else if (hq_ok(c, 2 * W_E > 64 ? 2 * W_E : 64) && !vd) {
      hq_stream_q(mq, xq, xs, pr_tap, c.arg1, (hf_t)(HLS_INT(8))c.arg0(15, 8), a4, probe, st,
                  sat);
    } else {  // refused or void at the fused site: its frames all the same
      if (vd) st = ST_OK;
      drain_vec(mq);
      quant_stubs(xq, xs, pr_tap, probe, a4, HQ_SITE);
    }
    done.write(done_word(c, UNIT_HADQ, st, st == ST_OK && sat ? 1 : 0));
  }
}

// Stage:      hadqf_task
// Function:   d_hadqf: d_had's command loop with hq_stream_f (status 0, 3, 8, the
//             saturation flag as the value at status 0); refused or void: the frame read
//             to last, the one-word stub (7; void 0); another opcode: nothing (7).
// Golden:     model/dk_hadq.py::hadqf_task
// Latency:    per HADQ: hq_stream_f's
// Loops:      cmd_loop: II=none (one command a trip, pipeline off)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             mq [stream]: mq;
//             mh [stream]: mh
// Parameters: W_E
template <typename CMD, typename DONE, typename MQ, typename MH>
static void hadqf_task(CMD &cmd, DONE &done, MQ &mq, MH &mh) {
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    DK_NOPIPE();
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_HADQF, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    bool sat = false;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (hq_ok(c, 2 * W_E) && !vd) {
      hq_stream_f(mq, mh, c.arg1, (hf_t)(HLS_INT(8))c.arg0(7, 0), st, sat);
    } else if (c.opcode == OP_HADQ) {
      if (vd) st = ST_OK;
      drain_vec(mq);
      mh.write(stub_vec());
    }
    done.write(done_word(c, UNIT_HADQF, st, st == ST_OK && sat ? 1 : 0));
  }
}
#endif
