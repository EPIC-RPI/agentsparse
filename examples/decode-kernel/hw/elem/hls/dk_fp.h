// Binary32 arithmetic of the element tasks, bit for bit the kernel emulator's
// (decode-kernel model/dk_fp.py, vendored as model/dkv_fp.py): every result flushed
// to a signed zero when subnormal; a non-finite result passes on, and the task tests its
// results with f_nf (status 3). Add, subtract and multiply are own functions in integer
// arithmetic (FADD_OWN, FMUL_OWN; 0 selects the tool's operators: the study's design log, R4), as are
// reciprocal, reciprocal square root, conversions and rounding. Portable core: no
// vendor header, no pragma (rules H1-H3).
#ifndef DK_FP_H
#define DK_FP_H
#include "dk_words.h"

#define F_SIGN 0x80000000u
#define F_ONE 0x3F800000u
#define F_INF 0x7F800000u
#define F_QNAN 0x7FC00000u
#define F_MIN_NORMAL 0x00800000u

// Stage:      b2f
// Function:   The float a binary32 bit pattern holds (a reinterpretation, no logic).
// Golden:     model/dk_elem.py::floats
// Latency:    combinational
// Interfaces: bits [level]: u;
//             value [level]: return
// Parameters: none
static inline float b2f(fb_t u) {
  union {
    uint32_t i;
    float f;
  } c;
  c.i = u.to_uint();
  return c.f;
}

// Stage:      f2b
// Function:   The binary32 bit pattern of a float (a reinterpretation, no logic).
// Golden:     model/dk_elem.py::bits
// Latency:    combinational
// Interfaces: value [level]: f;
//             bits [level]: return
// Parameters: none
static inline fb_t f2b(float f) {
  union {
    uint32_t i;
    float f;
  } c;
  c.f = f;
  return (fb_t)c.i;
}

// Stage:      ftz_bits
// Function:   The emulator's flush: a subnormal result becomes the zero of its sign; an
//             infinite or NaN result passes unchanged (the caller tests it with f_nf:
//             status 3).
// Golden:     model/dkv_fp.py::ftz
// Latency:    combinational
// Interfaces: result [level]: r;
//             flushed [level]: return
// Parameters: none
static inline fb_t ftz_bits(fb_t r) {
  return r(30, 23) == 0 ? (fb_t)(r & F_SIGN) : r;
}

// Stage:      f_nf
// Function:   Whether binary32 bits are infinite or NaN: a result the emulator raises
//             on (dk_fp.NonFinite, status 3). A non-finite operand of an add or multiply
//             with finite others gives a non-finite result, so a task tests the last
//             result of each chain and every value it compares or rounds.
// Golden:     model/dkv_fp.py::ftz
// Latency:    combinational
// Interfaces: bits [level]: u;
//             non-finite [level]: return
// Parameters: none
static inline bool f_nf(fb_t u) {
  return u(30, 23) == 255;
}

// Stage:      fadd_own
// Function:   ftz(a + b) in integer arithmetic: the operands ordered by magnitude, the
//             smaller significand shifted right with three extra bits (guard, round and a
//             sticky bit ORed into the last), added or subtracted, normalized, rounded to
//             nearest even. A sum below 2^-126 is exact in binary32 (both operands are
//             multiples of 2^-149) and becomes the zero of its sign; an exact cancellation
//             is +0; -0 + -0 is -0. A non-finite operand gives NaN.
// Golden:     model/dk_elem.py::fadd
// Latency:    combinational before the tool's balancing (an aligner, a 28-bit adder, a
//             leading-zero count and a normalizer)
// Interfaces: operands [level]: a, b;
//             sum [level]: return
// Parameters: none
static inline fb_t fadd_own(fb_t a, fb_t b) {
  const byte_t ea = a(30, 23), eb = b(30, 23);
  if (ea == 255 || eb == 255) return (fb_t)F_QNAN;
  if (eb == 0) return ea == 0 ? (fb_t)(a & b & F_SIGN) : a;
  if (ea == 0) return b;
  const bool swap = b(30, 0) > a(30, 0);
  const fb_t x = swap ? b : a, y = swap ? a : b;
  const byte_t d = (byte_t)(x(30, 23) - y(30, 23));
  const HLS_UINT(27) mx = (((HLS_UINT(27))1 << 23) | (HLS_UINT(27))x(22, 0)) << 3;
  const HLS_UINT(27) my0 = (((HLS_UINT(27))1 << 23) | (HLS_UINT(27))y(22, 0)) << 3;
  HLS_UINT(27) my = 1;  // shifted out entirely: the sticky bit alone
  if (d < 27) {
    const HLS_UINT(27) lost = my0 & ((((HLS_UINT(27))1) << d) - 1);
    my = (my0 >> d) | (HLS_UINT(27))(lost != 0 ? 1 : 0);
  }
  HLS_UINT(28) m = x[31] != y[31] ? (HLS_UINT(28))(mx - my) : (HLS_UINT(28))(mx + my);
  if (m == 0) return 0;
  HLS_INT(10) e = (HLS_INT(10))x(30, 23);
  if (m[27]) {
    m = (m >> 1) | (HLS_UINT(28))(m[0] ? 1 : 0);
    e = e + 1;
  } else {
    const HLS_UINT(5) lz = (HLS_UINT(5))(((HLS_UINT(27))m).countLeadingZeros());
    m = m << lz;
    e = e - lz;
  }
  HLS_UINT(25) sig = (HLS_UINT(25))m(26, 3);
  const bool up = m[2] && (m(1, 0) != 0 || sig[0]);
  sig = sig + (up ? 1 : 0);
  if (sig[24]) {
    sig = sig >> 1;
    e = e + 1;
  }
  const fb_t sz = x & F_SIGN;
  if (e <= 0) return sz;
  if (e >= 255) return sz | F_INF;
  return sz | ((fb_t)(HLS_UINT(8))e << 23) | (fb_t)sig(22, 0);
}

// Stage:      dk_reg
// Function:   A register on a value inside a pipeline: the value one cycle later (a
//             function of latency 1 that is never inlined); the identity in C.
// Golden:     model/dk_elem.py::fadd
// Latency:    1 cycle
// Interfaces: value [level]: d;
//             registered [level]: return
// Parameters: none
template <typename T>
static T dk_reg(T d) {
  DK_REG_FN();
  return d;
}

struct fadd_mid {  // fadd_own between its adder and its normaliser
  bool done;       // a special case: r is the result
  fb_t r, sz;      // the result of a special case; the sign of the sum
  HLS_UINT(28) m;  // the significand sum, three extra bits
  HLS_INT(10) e;   // the larger operand's exponent
};

// Stage:      fadd_align
// Function:   fadd_own's first half: the special cases (non-finite, zero operands), the
//             operands ordered by magnitude, the smaller aligned with guard, round and
//             sticky bits, the 28-bit add or subtract.
// Golden:     model/dk_elem.py::fadd
// Latency:    combinational (an aligner and a 28-bit adder)
// Interfaces: operands [level]: a, b;
//             partial sum [level]: return
// Parameters: none
static inline fadd_mid fadd_align(fb_t a, fb_t b) {
  fadd_mid v;
  v.done = true;
  v.m = 0;
  v.e = 0;
  v.sz = 0;
  const byte_t ea = a(30, 23), eb = b(30, 23);
  v.r = ea == 255 || eb == 255 ? (fb_t)F_QNAN
        : eb == 0              ? (ea == 0 ? (fb_t)(a & b & F_SIGN) : a)
        : ea == 0              ? b
                               : (fb_t)0;
  if (ea == 255 || eb == 255 || ea == 0 || eb == 0) return v;
  v.done = false;
  const bool swap = b(30, 0) > a(30, 0);
  const fb_t x = swap ? b : a, y = swap ? a : b;
  const byte_t d = (byte_t)(x(30, 23) - y(30, 23));
  const HLS_UINT(27) mx = (((HLS_UINT(27))1 << 23) | (HLS_UINT(27))x(22, 0)) << 3;
  const HLS_UINT(27) my0 = (((HLS_UINT(27))1 << 23) | (HLS_UINT(27))y(22, 0)) << 3;
  HLS_UINT(27) my = 1;  // shifted out entirely: the sticky bit alone
  if (d < 27) {
    const HLS_UINT(27) lost = my0 & ((((HLS_UINT(27))1) << d) - 1);
    my = (my0 >> d) | (HLS_UINT(27))(lost != 0 ? 1 : 0);
  }
  v.m = x[31] != y[31] ? (HLS_UINT(28))(mx - my) : (HLS_UINT(28))(mx + my);
  v.e = (HLS_INT(10))x(30, 23);
  v.sz = x & F_SIGN;
  return v;
}

// Stage:      fadd_norm
// Function:   fadd_own's second half: an exact cancellation is +0; the sum normalized
//             (a carry out, or a leading-zero count and a shift), rounded to nearest even,
//             flushed below 2^-126, infinite above the range.
// Golden:     model/dk_elem.py::fadd
// Latency:    combinational (a leading-zero count, a normalizer, an incrementer)
// Interfaces: partial sum [level]: v;
//             sum [level]: return
// Parameters: none
static inline fb_t fadd_norm(const fadd_mid &v) {
  if (v.done) return v.r;
  HLS_UINT(28) m = v.m;
  if (m == 0) return 0;
  HLS_INT(10) e = v.e;
  if (m[27]) {
    m = (m >> 1) | (HLS_UINT(28))(m[0] ? 1 : 0);
    e = e + 1;
  } else {
    const HLS_UINT(5) lz = (HLS_UINT(5))(((HLS_UINT(27))m).countLeadingZeros());
    m = m << lz;
    e = e - lz;
  }
  HLS_UINT(25) sig = (HLS_UINT(25))m(26, 3);
  const bool up = m[2] && (m(1, 0) != 0 || sig[0]);
  sig = sig + (up ? 1 : 0);
  if (sig[24]) {
    sig = sig >> 1;
    e = e + 1;
  }
  if (e <= 0) return v.sz;
  if (e >= 255) return v.sz | F_INF;
  return v.sz | ((fb_t)(HLS_UINT(8))e << 23) | (fb_t)sig(22, 0);
}

// Stage:      fadd_reg
// Function:   ftz(a + b), fadd_own's arithmetic with a register between the adder and the
//             normaliser (dk_reg): the same bits, one cycle more, a shorter path (d_rope's
//             rotation: the normaliser missed 300 MHz out of context in the kernel's
//             build). FADD_OWN = 0: the tool's operator, as fadd_z.
// Golden:     model/dk_elem.py::fadd
// Latency:    1 cycle plus the two halves
// Interfaces: operands [level]: a, b;
//             sum [level]: return
// Parameters: FADD_OWN
static inline fb_t fadd_reg(fb_t a, fb_t b) {
#if FADD_OWN
  return fadd_norm(dk_reg(fadd_align(a, b)));
#else
  return ftz_bits(f2b(b2f(a) + b2f(b)));
#endif
}

// Stage:      fadd_z
// Function:   ftz(a + b): the own adder (FADD_OWN = 1), or the tool's operator and the
//             flush (FADD_OWN = 0: bit-equal to the emulator on every probe vector,
//             the study's design log R4, but vendor IP, which Verilator and the stall check cannot
//             simulate).
// Golden:     model/dk_elem.py::fadd
// Latency:    the adder's depth (csynth report)
// Interfaces: operands [level]: a, b;
//             sum [level]: return
// Parameters: FADD_OWN
static inline fb_t fadd_z(fb_t a, fb_t b) {
#if FADD_OWN
  return fadd_own(a, b);
#else
  return ftz_bits(f2b(b2f(a) + b2f(b)));
#endif
}

// Stage:      fsub_z
// Function:   ftz(a - b) = ftz(a + (-b)) (IEEE subtraction, signed zeros included).
// Golden:     model/dk_elem.py::fsub
// Latency:    as fadd_z
// Interfaces: operands [level]: a, b;
//             difference [level]: return
// Parameters: FADD_OWN
static inline fb_t fsub_z(fb_t a, fb_t b) {
#if FADD_OWN
  return fadd_own(a, b ^ F_SIGN);
#else
  return ftz_bits(f2b(b2f(a) - b2f(b)));
#endif
}

// Stage:      fmul_own
// Function:   ftz(a * b) in integer arithmetic: the 48-bit significand product rounded to
//             nearest even; a product whose exponent falls below the normal range is the
//             zero of its sign unless IEEE rounding on the subnormal grid would reach
//             2^-126 (biased exponent 0 before rounding with a truncated significand of
//             all ones), which the emulator keeps and the tool's multiplier flushes
//             (the study's design log, R4). A non-finite operand gives NaN, an overflow infinity.
// Golden:     model/dk_elem.py::fmul
// Latency:    combinational before the tool's balancing (one 24 x 24 multiply)
// Interfaces: operands [level]: a, b;
//             product [level]: return
// Parameters: none
static inline fb_t fmul_own(fb_t a, fb_t b) {
  const fb_t sz = (a[31] ^ b[31]) ? (fb_t)F_SIGN : (fb_t)0;
  const byte_t ea = a(30, 23), eb = b(30, 23);
  if (ea == 255 || eb == 255) return (fb_t)F_QNAN;
  if (ea == 0 || eb == 0) return sz;
  const HLS_UINT(24) ma = ((HLS_UINT(24))1 << 23) | (HLS_UINT(24))a(22, 0);
  const HLS_UINT(24) mb = ((HLS_UINT(24))1 << 23) | (HLS_UINT(24))b(22, 0);
  const HLS_UINT(48) p = ma * mb;
  DK_DSP3(p);
  HLS_UINT(24) sig;
  bool rnd, sticky;
  if (p[47]) {
    sig = p(47, 24);
    rnd = p[23];
    sticky = p(22, 0) != 0;
  } else {
    sig = p(46, 23);
    rnd = p[22];
    sticky = p(21, 0) != 0;
  }
  HLS_INT(11) e = (HLS_INT(11))ea + (HLS_INT(11))eb - 127 + (p[47] ? 1 : 0);
  if (e <= 0) return (e == 0 && sig == 0xFFFFFF) ? (fb_t)(sz | F_MIN_NORMAL) : sz;
  HLS_UINT(25) r = (HLS_UINT(25))sig + ((rnd && (sticky || sig[0])) ? 1 : 0);
  if (r[24]) {
    r = r >> 1;
    e = e + 1;
  }
  if (e >= 255) return (fb_t)(sz | F_INF);
  return sz | ((fb_t)(HLS_UINT(8))e << 23) | (fb_t)r(22, 0);
}

// Stage:      fmul_z
// Function:   ftz(a * b): the own multiply (FMUL_OWN = 1), or the tool's operator and the
//             flush (FMUL_OWN = 0, which differs from the emulator on products just below
//             2^-126: the study's design log, R4).
// Golden:     model/dk_elem.py::fmul
// Latency:    the multiplier's pipeline depth (csynth report)
// Interfaces: operands [level]: a, b;
//             product [level]: return
// Parameters: FMUL_OWN
static inline fb_t fmul_z(fb_t a, fb_t b) {
#if FMUL_OWN
  return fmul_own(a, b);
#else
  return ftz_bits(f2b(b2f(a) * b2f(b)));
#endif
}

// Stage:      f_key
// Function:   The monotonic integer key of binary32 bits (C30): negative values inverted,
//             positive ones with the top bit set, so that -0 < +0 and keys order as floats.
// Golden:     model/dk_elem.py::f32_key
// Latency:    combinational
// Interfaces: bits [level]: u;
//             key [level]: return
// Parameters: none
static inline fb_t f_key(fb_t u) {
  return u[31] ? (fb_t)(~u) : (fb_t)(u | F_SIGN);
}

// Stage:      key_bits
// Function:   The binary32 bits of a monotonic key (the inverse of f_key).
// Golden:     model/dk_elem.py::f32_key
// Latency:    combinational
// Interfaces: key [level]: k;
//             bits [level]: return
// Parameters: none
static inline fb_t key_bits(fb_t k) {
  return k[31] ? (fb_t)(k & ~F_SIGN) : (fb_t)(~k);
}

// Stage:      f_isnan
// Function:   Whether binary32 bits are a NaN.
// Golden:     model/dkv_emu.py::argmax_c30
// Latency:    combinational
// Interfaces: bits [level]: u;
//             nan [level]: return
// Parameters: none
static inline bool f_isnan(fb_t u) {
  return u(30, 23) == 255 && u(22, 0) != 0;
}
#endif
