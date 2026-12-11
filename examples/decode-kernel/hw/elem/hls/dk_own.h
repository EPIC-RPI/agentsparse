// The kernel's own functions in integer arithmetic (kernel contract PROPOSED P2, P3, P4;
// emulator model/dkv_fp.py): recip, rsqrt, int-to-float, round half to even, the row-scale
// ldexp and the table sigmoid. Portable core: no vendor header, no pragma (H1-H3).
#ifndef DK_OWN_H
#define DK_OWN_H
#include "dk_fp.h"
#include "sig_table.h"

// Stage:      recip_own
// Function:   recip(x) for a normal binary32: the binary32 nearest 1/x, ties to even
//             (P2), flushed: 2^48 / significand by restoring division, one quotient bit a
//             step, rounded with the remainder as sticky bit. Zero, subnormal or
//             non-finite x gives NaN (the emulator raises: status 3).
// Golden:     model/dkv_fp.py::recip
// Latency:    25 cycles of the division loop plus a few (recip_div: II=1, 25 trips)
// Loops:      recip_div: II=1
// Interfaces: operand [level]: x;
//             reciprocal [level]: return
// Parameters: none
static fb_t recip_own(fb_t x) {
  const byte_t eb = x(30, 23);
  const fb_t sz = x[31] ? (fb_t)F_SIGN : (fb_t)0;
  if (eb == 0 || eb == 255) return (fb_t)F_QNAN;
  if (x(22, 0) == 0) return eb >= 254 ? sz : (fb_t)(sz | ((fb_t)(254 - eb) << 23));
  const HLS_UINT(26) m = ((HLS_UINT(26))1 << 23) | (HLS_UINT(26))x(22, 0);
  HLS_UINT(26) r = (HLS_UINT(26))1 << 24;  // the dividend's bits 48..24
  HLS_UINT(25) q = 0;
recip_div:
  for (int i = 0; i < 25; i++) {
    const bool ge = r >= m;
    q = (q << 1) | (HLS_UINT(25))(ge ? 1 : 0);
    r = ((ge ? (HLS_UINT(26))(r - m) : r) << 1);
  }
  HLS_UINT(25) sig = q >> 1;  // q in (2^24, 2^25): 24 bits, then the round bit
  const bool up = q[0] && (r != 0 || sig[0]);
  sig = sig + (up ? 1 : 0);
  HLS_INT(10) f = (HLS_INT(10))253 - (HLS_INT(10))eb;
  if (sig[24]) {
    sig = sig >> 1;
    f = f + 1;
  }
  if (f <= 0) return sz;
  return sz | ((fb_t)(HLS_UINT(8))f << 23) | (fb_t)sig(22, 0);
}

// Stage:      rsqrt_quot
// Function:   floor(2^80 / n) for n in [2^23, 2^25) by restoring division (the division
//             step of the emulator's rsqrt, s = 40).
// Golden:     model/dk_elem.py::rsqrt_quotient
// Latency:    58 cycles (rsqrt_qdiv: II=1, 58 trips)
// Loops:      rsqrt_qdiv: II=1
// Interfaces: divisor [level]: n;
//             quotient [level]: return
// Parameters: none
static HLS_UINT(58) rsqrt_quot(HLS_UINT(25) n) {
  HLS_UINT(27) r = (HLS_UINT(27))1 << 23;  // the dividend's bits 80..57
  HLS_UINT(58) q = 0;
rsqrt_qdiv:
  for (int i = 0; i < 58; i++) {
    const bool ge = r >= n;
    q = (q << 1) | (HLS_UINT(58))(ge ? 1 : 0);
    r = ((ge ? (HLS_UINT(27))(r - n) : r) << 1);
  }
  return q;
}

// Stage:      rsqrt_isqrt
// Function:   floor(sqrt(d)) of a 58-bit d, digit by digit (the square-root step of the
//             emulator's rsqrt, math.isqrt).
// Golden:     model/dk_elem.py::isqrt_floor
// Latency:    29 cycles (rsqrt_sqloop: II=1, 29 trips)
// Loops:      rsqrt_sqloop: II=1
// Interfaces: radicand [level]: d;
//             root [level]: return
// Parameters: none
static HLS_UINT(29) rsqrt_isqrt(HLS_UINT(58) d) {
  HLS_UINT(59) num = d, res = 0, one = (HLS_UINT(59))1 << 56;
rsqrt_sqloop:
  for (int i = 0; i < 29; i++) {
    const HLS_UINT(59) t = res + one;
    if (num >= t) {
      num = num - t;
      res = (res >> 1) + one;
    } else {
      res = res >> 1;
    }
    one = one >> 2;
  }
  return (HLS_UINT(29))res;
}

// Stage:      rsqrt_own
// Function:   rsqrt(x) for a positive normal binary32: the binary32 nearest 1/sqrt(x)
//             (P2). x = n 2^k with k even; q = floor(sqrt(floor(2^80 / n))) =
//             floor(2^40 / sqrt(n)) has 28 or 29 bits; its top 24 bits rounded by the
//             next bit (the exact value is never a midpoint: the study's design log), times
//             2^(shift - 40 - k / 2). A non-positive, subnormal or non-finite x gives NaN.
// Golden:     model/dkv_fp.py::rsqrt
// Latency:    the division (58) and square-root (29) loops plus a few cycles
// Interfaces: operand [level]: x;
//             result [level]: return
// Parameters: none
static fb_t rsqrt_own(fb_t x) {
  const byte_t eb = x(30, 23);
  if (x[31] || eb == 0 || eb == 255) return (fb_t)F_QNAN;
  HLS_UINT(25) n = ((HLS_UINT(25))1 << 23) | (HLS_UINT(25))x(22, 0);
  HLS_INT(10) k = (HLS_INT(10))eb - 150;
  if (k[0]) {
    n = n << 1;
    k = k - 1;
  }
  const HLS_UINT(29) q = rsqrt_isqrt(rsqrt_quot(n));
  const bool wide = q[28];  // 29 bits: shift 5, else 28 bits: shift 4
  HLS_UINT(25) q24 = wide ? (HLS_UINT(25))(q >> 5) : (HLS_UINT(25))(q >> 4);
  const bool up = wide ? q[4] : q[3];
  q24 = q24 + (up ? 1 : 0);
  HLS_INT(10) f = (HLS_INT(10))110 + (wide ? 5 : 4) - (k >> 1);
  if (q24[24]) {
    q24 = q24 >> 1;
    f = f + 1;
  }
  return ((fb_t)(HLS_UINT(8))f << 23) | (fb_t)q24(22, 0);
}

// Stage:      i2f_own
// Function:   An integer (|v| < 2^53; the tasks pass int48) to binary32, round to nearest,
//             ties to even (P4): the leading one found, the significand shifted to 24
//             bits, the bits below rounded.
// Golden:     model/dkv_fp.py::i2f
// Latency:    combinational before the tool's balancing
// Interfaces: integer [level]: v;
//             float [level]: return
// Parameters: none
static inline fb_t i2f_own(HLS_INT(64) v) {
  const bool neg = v < 0;
  const HLS_UINT(64) m = neg ? (HLS_UINT(64))(-v) : (HLS_UINT(64))v;
  if (m == 0) return 0;
  HLS_UINT(7) p = (HLS_UINT(7))(63 - m.countLeadingZeros());
  HLS_UINT(25) sig;
  if (p <= 23) {
    sig = (HLS_UINT(25))(m << (23 - p));
  } else {
    const HLS_UINT(7) sh = p - 23;
    const HLS_UINT(64) rem = m & (((HLS_UINT(64))1 << sh) - 1);
    const HLS_UINT(64) half = (HLS_UINT(64))1 << (sh - 1);
    sig = (HLS_UINT(25))(m >> sh);
    sig = sig + ((rem > half || (rem == half && sig[0])) ? 1 : 0);
    if (sig[24]) {
      sig = sig >> 1;
      p = p + 1;
    }
  }
  return (neg ? (fb_t)F_SIGN : (fb_t)0) | ((fb_t)(p + 127) << 23) | (fb_t)sig(22, 0);
}

// Stage:      rne_own
// Function:   Round half to even of a binary32 value to an integer (P4), saturated at
//             +-1024 (every caller clamps to at most 255 after it). DEFECT = 2 plants
//             round half away from zero (negative control, the study's design log).
// Golden:     model/dkv_fp.py::rne
// Latency:    combinational
// Interfaces: value [level]: v;
//             integer [level]: return
// Parameters: DEFECT
static inline HLS_INT(12) rne_own(fb_t v) {
  const byte_t eb = v(30, 23);
  if (eb < 126) return 0;  // |v| < 0.5, zero included
  if (eb >= 137) return v[31] ? (HLS_INT(12))(-1024) : (HLS_INT(12))1024;
  const HLS_UINT(25) m = ((HLS_UINT(25))1 << 23) | (HLS_UINT(25))v(22, 0);
  const HLS_UINT(5) sh = (HLS_UINT(5))(150 - eb);  // 14 .. 24
  const HLS_UINT(25) ip = m >> sh;
  const HLS_UINT(25) fr = m & (((HLS_UINT(25))1 << sh) - 1);
  const HLS_UINT(25) half = (HLS_UINT(25))1 << (sh - 1);
#if DEFECT == 2
  const bool up = fr >= half;
#else
  const bool up = fr > half || (fr == half && ip[0]);
#endif
  const HLS_INT(12) r = (HLS_INT(12))(ip + (up ? 1 : 0));
  return v[31] ? (HLS_INT(12))(-r) : r;
}

// Stage:      ldexp_own
// Function:   row_scale's factor t = ftz(ldexp(s, -e)): the exponent field moved by -e; a
//             result below the normal range is the zero of its sign, except a field of 0
//             with a significand of all ones, which IEEE rounds up to 2^-126; an overflow
//             gives infinity and a non-finite s passes (f_nf: status 3).
// Golden:     model/dk_elem.py::ldexp_ftz
// Latency:    combinational
// Interfaces: scale [level]: s;
//             row exponent [level]: e;
//             factor [level]: return
// Parameters: none
static inline fb_t ldexp_own(fb_t s, HLS_INT(8) e) {
  const byte_t eb = s(30, 23);
  const fb_t sz = s & F_SIGN;
  if (eb == 255) return s;
  if (eb == 0) return sz;
  const HLS_INT(11) f = (HLS_INT(11))eb - (HLS_INT(11))e;
  if (f >= 255) return sz | F_INF;
  if (f >= 1) return sz | ((fb_t)(HLS_UINT(8))f << 23) | (fb_t)s(22, 0);
  if (f == 0 && s(22, 0) == 0x7FFFFF) return sz | F_MIN_NORMAL;
  return sz;
}

// Stage:      sig_split
// Function:   For u = (x + 16) * 32 in [0, 1024]: the table index i = min(floor(u), 1023)
//             and t = u - i, both exact from u's bits (P3 step 2).
// Golden:     model/dk_elem.py::sig_index
// Latency:    combinational
// Interfaces: position [level]: u;
//             index and fraction [level]: i, t
// Parameters: none
static inline void sig_split(fb_t u, HLS_UINT(10) &i, fb_t &t) {
  const byte_t eb = u(30, 23);
  i = 0;
  t = u;
  if (eb < 127) return;  // u < 1 (zero included): i = 0, t = u
  const HLS_UINT(24) m = ((HLS_UINT(24))1 << 23) | (HLS_UINT(24))u(22, 0);
  const HLS_UINT(5) sh = (HLS_UINT(5))(150 - eb);  // 23 - E, E = 0 .. 10
  const HLS_UINT(24) ip = m >> sh;
  const HLS_UINT(24) fr = m & (((HLS_UINT(24))1 << sh) - 1);
  if (ip > 1023) {  // u = 1024: i = 1023, t = 1
    i = 1023;
    t = F_ONE;
    return;
  }
  i = (HLS_UINT(10))ip;
  t = 0;
  if (fr == 0) return;
  const HLS_UINT(5) p = (HLS_UINT(5))(23 - fr.countLeadingZeros());  // leading one of fr
  const HLS_UINT(24) sig = fr << (23 - p);
  t = ((fb_t)(eb + p - 23) << 23) | (fb_t)sig(22, 0);
}

// Stage:      sig_eval
// Function:   The table sigmoid (P3): 0 below -16, 1 from 16, NaN passes; else
//             u = (x + 16) * 32 (the multiply by 32 as an exponent step: exact),
//             y = y_i + t * (y_{i+1} - y_i), each a flushed binary32 operation.
//             DEFECT = 3 plants a table index one too high (negative control).
// Golden:     model/dkv_fp.py::sigmoid
// Latency:    an adder, the table read, a subtracter, a multiplier and an adder in series
// Interfaces: operand [level]: x;
//             sigmoid [level]: return
// Parameters: DEFECT
static inline fb_t sig_eval(fb_t x) {
  const fb_t k = f_key(x);
  if (f_isnan(x)) return x;
  if (k < (fb_t)SIG_KEY_LO) return 0;
  if (k >= (fb_t)SIG_KEY_HI) return F_ONE;
  const fb_t s = fadd_z(x, SIG_SIXTEEN);
  const fb_t u = s == 0 ? (fb_t)0 : (fb_t)(s + ((fb_t)SIG_SHIFT << 23));
  HLS_UINT(10) i;
  fb_t t;
  sig_split(u, i, t);
#if DEFECT == 3
  const HLS_UINT(11) j = i == 1023 ? (HLS_UINT(11))1023 : (HLS_UINT(11))(i + 1);
#else
  const HLS_UINT(11) j = i;
#endif
  const fb_t y0 = SIG_TAB[j], y1 = SIG_TAB[j + 1];
  return fadd_z(y0, fmul_z(t, fsub_z(y1, y0)));
}
#endif
