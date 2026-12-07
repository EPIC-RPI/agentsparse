// Exact-width ap_int<W> / ap_uint<W> for plain g++ (C++17) builds of a portable HLS core.
//
// A stand-in for Vitis HLS's <ap_int.h> when the core is compiled by an ordinary C++
// compiler, so that the software build computes the same bits as Vitis C simulation.
// Written from the documented and observed behaviour of Vitis HLS 2023.2's ap_int (its
// C-simulation model); it shares no code with it and needs no vendor header.
//
// Bit-accurate with Vitis HLS 2023.2 C simulation, for any width W >= 1, on the operations
// its differential test compares (tests/test_hls_compat.py, widths 1 to 1024):
//   - construction / assignment from every C integer type, bool, unscoped enums, other
//     ap widths and signednesses (truncate, or extend by the SOURCE's signedness), float
//     and double, strings ("0x..", "0b..", "-12", or with a radix);
//   - + - * / % & | ^ with ap values, C integers, bit and range selects on either side,
//     with Vitis' result types (W1+W2 for *, max(..)+1 for + and -, W1+S2 for /, ...);
//   - compound assignment (+= -= *= /= %= &= |= ^= <<= >>=, truncating to the left type),
//     ++ and -- (pre and post), unary - (W+1 bits, signed) ~ ! +;
//   - << and >> by C integers and by ap values: the result keeps the left type, a negative
//     amount shifts the other way, an amount >= W gives 0 (or the sign, shifting right);
//   - == != < <= > >=;
//   - x[i] (readable and assignable), test, get_bit, set_bit, set, clear, invert,
//     range(hi, lo) and x(hi, lo) (readable and assignable; hi < lo selects the bits in
//     reverse order), concatenation (a, b) and a.concat(b) of values, selects and other
//     concatenations (readable, assignable) and with C integers (a value), and/or/xor
//     reductions, lrotate, rrotate, reverse, countLeadingZeros, to_int, to_uint, to_int64,
//     to_uint64, to_long, to_ulong, to_bool, to_char, to_short, length(), to_string,
//     operator<< on an ostream;
//   - implicit conversion to long long (ap_int) / unsigned long long (ap_uint) at every
//     width, keeping the low 64 bits (as Vitis does; used for array indices, printf casts).
//
// Vitis' quirks are reproduced on purpose, so that both builds agree. The notable ones:
//   - mixed signedness: <, <=, >, >= compare like C (a negative signed value is larger than
//     any unsigned one) when either width is >= 32 and the unsigned operand is at least as
//     wide; otherwise by value. == compares the bit patterns extended to max(W1, W2, 32)
//     bits, except same-width operands of up to 64 bits, which compare by value;
//   - / and % run in M = max(W1, W2) + 1 bits, unsigned (on M-bit patterns) when the wider
//     operand is unsigned: ap_uint<16>(40000) / ap_int<8>(-2) == 0; above 64 bits
//     (W1 > 64) an unsigned dividend makes % unsigned whatever the divisor;
//   - with a C integer on the left of an ap value, the result type is the one with the ap
//     value on the left (int / ap_int<1> is 2 bits); a range select next to an ap value
//     names the result type with its variable's signedness;
//   - shift amounts given as ap values (and every compound shift, whose C-integer amount
//     becomes an ap value first) use their low 32 bits;
//   - double -> ap_int keeps only 25 bits of the magnitude for |d| in [2^24, 2^53)
//     (ap_int<64>(3e7) == -3554432); strings longer than 64 bits saturate (W <= 64);
//   - xor_reduce of a negative value of W <= 64 bits counts its sign extension to 64 bits;
//     nand_reduce above 64 bits is or_reduce; a range select's and/or/xor_reduce skips its
//     highest bit; range |= / &= / ^= apply to the whole variable; to_bool() and implicit
//     bool tests look at the low 64 bits; lrotate / rrotate of a negative value above 64
//     bits shift its sign extension in; (concatenation, negative C integer) fills the
//     upper bits with ones.
// One known divergence, where Vitis is wrong: above 64 bits its C-simulation long division
// returns wrong quotients and remainders for some operands (divisors near all ones, for
// instance); this header divides exactly.
//
// NOT supported (compile error, or not compared against Vitis): ap_fixed / ap_ufixed and
// everything built on them; half; volatile ap objects; istream >>; to_double / to_float of
// values that do not fit in 64 bits (computed sensibly, not as Vitis does); arithmetic
// other than & | ^ and shifts between a concatenation and a non-concatenation (Vitis falls
// back to 64-bit C arithmetic through the implicit conversion; so does this header);
// Vitis' overflow warnings (__AP_INT_WARNING__) and its AP_INT_MAX_W limit. Division or
// modulo by zero is undefined. Default-constructed values are zero (Vitis C simulation
// leaves a local indeterminate, and zeroes it only when value-initialised). An index out
// of range in range() stops the program; in x[i] and test() it is an assert.
//
// Plain C++17, header only. Values of width <= 64 live in one 64-bit word.
#ifndef HLS_COMPAT_APINT_H
#define HLS_COMPAT_APINT_H

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <type_traits>

template <int W, bool S> struct ap_int_base;
template <int W> struct ap_int;
template <int W> struct ap_uint;
template <int W, bool S> class ap_range_ref;
template <int W, bool S> class ap_bit_ref;
template <int W1, class T1, int W2, class T2> class ap_concat_ref;

namespace ap_detail {

typedef std::uint64_t u64;
typedef std::int64_t i64;

constexpr int max_(int a, int b) { return a > b ? a : b; }
constexpr int min_(int a, int b) { return a < b ? a : b; }
constexpr int nwords(int w) { return (w + 63) / 64; }
constexpr u64 low_mask(int bits) { return bits >= 64 ? ~0ull : ((1ull << bits) - 1); }

template <int W, bool S> struct factory { typedef ap_uint<W> type; };
template <int W> struct factory<W, true> { typedef ap_int<W> type; };
template <int W, bool S> using ap_t = typename factory<W, S>::type;

// Result types of a binary operation between (W1,S1) and (W2,S2), as Vitis defines them.
template <int W1, bool S1, int W2, bool S2> struct rtype {
  static constexpr int mult_w = W1 + W2;
  static constexpr bool mult_s = S1 || S2;
  static constexpr int plus_w = max_(W1 + (S2 && !S1), W2 + (S1 && !S2)) + 1;
  static constexpr bool plus_s = S1 || S2;
  static constexpr int minus_w = plus_w;
  static constexpr bool minus_s = true;
  static constexpr int div_w = W1 + S2;
  static constexpr bool div_s = S1 || S2;
  static constexpr int mod_w = min_(W1, W2 + (!S2 && S1));
  static constexpr bool mod_s = S1;
  static constexpr int logic_w = max_(W1 + (S2 && !S1), W2 + (S1 && !S2));
  static constexpr bool logic_s = S1 || S2;
};

// C integer operands (and unscoped enums, which promote to int like a C integer).
template <class T, class = void> struct cint {
  static constexpr bool ok = false;
};
template <class T>
struct cint<T, typename std::enable_if<std::is_integral<T>::value>::type> {
  static constexpr bool ok = true;
  static constexpr int width = std::is_same<T, bool>::value ? 1 : int(sizeof(T) * 8);
  static constexpr bool sign = std::is_signed<T>::value;
};
template <class T>
struct cint<T, typename std::enable_if<std::is_enum<T>::value &&
                                       std::is_convertible<T, long long>::value>::type> {
  typedef decltype(+T()) P;
  static constexpr bool ok = true;
  static constexpr int width = int(sizeof(P) * 8);
  static constexpr bool sign = std::is_signed<P>::value;
};

// Operand kinds.
enum { K_NONE = 0, K_AP, K_RANGE, K_BIT, K_CONCAT, K_CINT };
template <int W, bool S> std::true_type ap_probe(const ap_int_base<W, S>*);
std::false_type ap_probe(...);
template <class T> struct kind_raw {
  static constexpr int value =
      cint<T>::ok ? K_CINT
                  : (decltype(ap_probe(static_cast<const T*>(nullptr)))::value ? K_AP : K_NONE);
};
template <int W, bool S> struct kind_raw<ap_range_ref<W, S> > {
  static constexpr int value = K_RANGE;
};
template <int W, bool S> struct kind_raw<ap_bit_ref<W, S> > {
  static constexpr int value = K_BIT;
};
template <int W1, class T1, int W2, class T2> struct kind_raw<ap_concat_ref<W1, T1, W2, T2> > {
  static constexpr int value = K_CONCAT;
};
template <class T> struct kind {
  static constexpr int value =
      kind_raw<typename std::remove_cv<typename std::remove_reference<T>::type>::type>::value;
};

// Which operand pairs Vitis gives ap semantics (anything else falls back to C arithmetic
// through the implicit conversions, as in Vitis).
template <class A, class B> struct ok_arith {  // + - * / %
  static constexpr int a = kind<A>::value, b = kind<B>::value;
  static constexpr bool value =
      (a == K_AP && (b == K_AP || b == K_CINT || b == K_RANGE || b == K_BIT)) ||
      (b == K_AP && (a == K_CINT || a == K_RANGE || a == K_BIT)) ||
      (a == K_RANGE && (b == K_RANGE || b == K_CINT)) || (a == K_CINT && b == K_RANGE) ||
      (a == K_CONCAT && b == K_CONCAT);
};
template <class A, class B> struct ok_logic {  // & | ^
  static constexpr int a = kind<A>::value, b = kind<B>::value;
  static constexpr bool value = ok_arith<A, B>::value && !(a == K_AP && b == K_CONCAT);
};
template <class A, class B> struct ok_logic_concat {  // ap & | ^ concat (member in Vitis)
  static constexpr bool value = kind<A>::value == K_AP && kind<B>::value == K_CONCAT;
};
template <class A, class B> struct ok_rel {
  static constexpr int a = kind<A>::value, b = kind<B>::value;
  static constexpr bool value =
      ok_arith<A, B>::value || (a == K_AP && b == K_CONCAT) || (a == K_CONCAT && b == K_AP) ||
      (a == K_CONCAT && b == K_CINT) || (a == K_CINT && b == K_CONCAT);
};
template <class A, class B> struct ok_shift {
  static constexpr int a = kind<A>::value, b = kind<B>::value;
  static constexpr bool value =
      (a == K_AP && (b == K_AP || b == K_CINT || b == K_RANGE || b == K_BIT)) ||
      (a == K_RANGE && (b == K_AP || b == K_CINT || b == K_RANGE)) ||
      (a == K_CONCAT && (b == K_CINT || b == K_CONCAT));
};
template <class A, class B> struct ok_concat {
  static constexpr int a = kind<A>::value, b = kind<B>::value;
  static constexpr bool ref_a = a == K_AP || a == K_RANGE || a == K_BIT || a == K_CONCAT;
  static constexpr bool ref_b = b == K_AP || b == K_RANGE || b == K_BIT || b == K_CONCAT;
  static constexpr bool value = ref_a && ref_b;
  static constexpr bool with_int = (ref_a && b == K_CINT) || (a == K_CINT && ref_b);
};
template <class T> struct ok_assign_src {  // right-hand side of a compound assignment
  static constexpr int k = kind<T>::value;
  static constexpr bool value = k == K_AP || k == K_CINT || k == K_RANGE || k == K_BIT ||
                                k == K_CONCAT;
};

template <int W1, bool S1, int W2, bool S2> struct ops;  // defined after the classes

// The ap value an operand stands for (defined after the classes).
template <int W, bool S> const ap_int_base<W, S>& as_ap(const ap_int_base<W, S>& x);
template <int W, bool S> ap_int_base<W, false> as_ap(const ap_range_ref<W, S>& r);
template <int W, bool S> ap_int_base<1, false> as_ap(const ap_bit_ref<W, S>& b);
template <int W1, class T1, int W2, class T2>
ap_int_base<W1 + W2, false> as_ap(const ap_concat_ref<W1, T1, W2, T2>& c);
template <class T, typename std::enable_if<cint<T>::ok, int>::type = 0>
ap_int_base<cint<T>::width, cint<T>::sign> as_ap(const T& x);
template <int W1, bool S1, int W2, bool S2>
typename ops<W1, S1, W2, S2>::quot_t div_any(const ap_int_base<W1, S1>& a,
                                             const ap_int_base<W2, S2>& b);
template <int W1, bool S1, int W2, bool S2>
typename ops<W1, S1, W2, S2>::mod_t mod_any(const ap_int_base<W1, S1>& a,
                                            const ap_int_base<W2, S2>& b);

inline void mul64(u64 a, u64 b, u64& lo, u64& hi) {
  const u64 m = 0xFFFFFFFFull;
  u64 a0 = a & m, a1 = a >> 32, b0 = b & m, b1 = b >> 32;
  u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  u64 mid = (p00 >> 32) + (p01 & m) + (p10 & m);
  lo = (p00 & m) | (mid << 32);
  hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

[[noreturn]] inline void range_error(int hi, int lo, int w) {
  std::fprintf(stderr, "ERROR: range(%d, %d) out of bounds for a %d-bit ap value\n", hi, lo, w);
  std::abort();
}

// Unsigned division with remainder of n-word patterns (n >= 1).
inline void udivrem(const u64* a, const u64* b, u64* q, u64* r, int nbits, int n) {
  if (n == 1) {
    if (q) q[0] = a[0] / b[0];
    if (r) r[0] = a[0] % b[0];
    return;
  }
  u64 rem[64 + 1] = {};
  u64* rr = rem;
  u64* big = nullptr;
  if (n > 64) {
    big = new u64[n]();
    rr = big;
  }
  if (q)
    for (int i = 0; i < n; ++i) q[i] = 0;
  for (int bit = nbits - 1; bit >= 0; --bit) {
    for (int i = n - 1; i > 0; --i) rr[i] = (rr[i] << 1) | (rr[i - 1] >> 63);
    rr[0] = (rr[0] << 1) | ((a[bit >> 6] >> (bit & 63)) & 1u);
    bool ge = true;
    for (int i = n - 1; i >= 0; --i)
      if (rr[i] != b[i]) {
        ge = rr[i] > b[i];
        break;
      }
    if (ge) {
      u64 br = 0;
      for (int i = 0; i < n; ++i) {
        u64 d = rr[i] - b[i];
        u64 b1 = rr[i] < b[i];
        u64 d2 = d - br;
        br = b1 | (d < br);
        rr[i] = d2;
      }
      if (q) q[bit >> 6] |= 1ull << (bit & 63);
    }
  }
  if (r)
    for (int i = 0; i < n; ++i) r[i] = rr[i];
  delete[] big;
}

// Division / remainder in M bits, signed (values) or unsigned (M-bit patterns).
template <int M, bool SP>
void divmod(const ap_int_base<M, SP>& l, const ap_int_base<M, SP>& r, ap_int_base<M, SP>* q,
            ap_int_base<M, SP>* rem, bool signed_op) {
  typedef ap_int_base<M, SP> T;
  constexpr int n = T::N;
  if (n == 1) {
    if (signed_op) {
      i64 x = static_cast<i64>(l.w_[0]), y = static_cast<i64>(r.w_[0]);
      if (q) q->from_u64_(static_cast<u64>(x / y), x / y < 0);
      if (rem) rem->from_u64_(static_cast<u64>(x % y), x % y < 0);
    } else {
      u64 mask = low_mask(M);
      u64 x = l.w_[0] & mask, y = r.w_[0] & mask;
      if (q) q->from_u64_(x / y, false);
      if (rem) rem->from_u64_(x % y, false);
    }
    return;
  }
  ap_int_base<M, false> a(l), b(r);  // M-bit patterns
  bool na = false, nb = false;
  if (signed_op) {
    na = l.neg_();
    nb = r.neg_();
    if (na) a = -a;
    if (nb) b = -b;
  }
  ap_int_base<M, false> qq, rr;
  udivrem(a.w_, b.w_, qq.w_, rr.w_, M, n);
  if (q) {
    q->from_(qq);
    if (signed_op && na != nb) *q = -*q;
  }
  if (rem) {
    rem->from_(rr);
    if (signed_op && na) *rem = -*rem;
  }
}

template <int W1, bool S1, int W2, bool S2> struct ops {
  typedef rtype<W1, S1, W2, S2> R;
  typedef ap_t<R::plus_w, R::plus_s> plus_t;
  typedef ap_t<R::minus_w, R::minus_s> minus_t;
  typedef ap_t<R::mult_w, R::mult_s> mult_t;
  typedef ap_t<R::div_w, R::div_s> quot_t;
  typedef ap_t<R::mod_w, R::mod_s> mod_t;
  typedef ap_t<R::logic_w, R::logic_s> logic_t;
  typedef ap_int_base<W1, S1> A;
  typedef ap_int_base<W2, S2> B;

  static plus_t add(const A& a, const B& b) {
    plus_t r;
    if (plus_t::N == 1) {
      r.w_[0] = a.w_[0] + b.w_[0];
    } else {
      u64 c = 0;
      for (int i = 0; i < plus_t::N; ++i) {
        u64 x = a.word_(i), y = b.word_(i), s = x + y;
        u64 c1 = s < x;
        r.w_[i] = s + c;
        c = c1 | (r.w_[i] < s);
      }
    }
    r.norm_();
    return r;
  }
  static minus_t sub(const A& a, const B& b) {
    minus_t r;
    if (minus_t::N == 1) {
      r.w_[0] = a.w_[0] - b.w_[0];
    } else {
      u64 br = 0;
      for (int i = 0; i < minus_t::N; ++i) {
        u64 x = a.word_(i), y = b.word_(i), d = x - y;
        u64 b1 = x < y;
        r.w_[i] = d - br;
        br = b1 | (d < br);
      }
    }
    r.norm_();
    return r;
  }
  template <class T> static void mul_into(T& r, const A& a, const B& b) {
    constexpr int n = T::N;
    if (n == 1) {
      r.w_[0] = a.w_[0] * b.w_[0];
    } else {
      u64 acc[n] = {};
      for (int i = 0; i < n; ++i) {
        u64 ai = a.word_(i);
        if (!ai) continue;
        u64 carry = 0;
        for (int j = 0; i + j < n; ++j) {
          u64 lo, hi;
          mul64(ai, b.word_(j), lo, hi);
          u64 t = acc[i + j] + lo;
          u64 c1 = t < lo;
          u64 t2 = t + carry;
          u64 c2 = t2 < t;
          acc[i + j] = t2;
          carry = hi + c1 + c2;
        }
      }
      for (int i = 0; i < n; ++i) r.w_[i] = acc[i];
    }
    r.norm_();
  }
  static mult_t mul(const A& a, const B& b) {
    mult_t r;
    mul_into(r, a, b);
    return r;
  }
  static A mul_trunc(const A& a, const B& b) {
    A r;
    mul_into(r, a, b);
    return r;
  }
  static constexpr bool any = S1 || S2;
  static constexpr int M = max_(W1 + any, W2 + any);
  static constexpr bool SP = W1 > W2 ? S1 : (W2 > W1 ? S2 : any);
  static quot_t div(const A& a, const B& b) {
    ap_int_base<M, SP> l(a), r(b), q;
    divmod(l, r, &q, (ap_int_base<M, SP>*)nullptr, SP);
    return quot_t(q);
  }
  static mod_t mod(const A& a, const B& b) {
    constexpr bool eff = SP && (W1 <= 64 ? any : S1);
    ap_int_base<M, SP> l(a), r(b), rem;
    divmod(l, r, (ap_int_base<M, SP>*)nullptr, &rem, eff);
    return mod_t(rem);
  }
#define AP_LOGIC(NAME, OP)                                             \
  static logic_t NAME(const A& a, const B& b) {                        \
    logic_t r;                                                         \
    for (int i = 0; i < logic_t::N; ++i) r.w_[i] = a.word_(i) OP b.word_(i); \
    r.norm_();                                                         \
    return r;                                                          \
  }
  AP_LOGIC(band, &)
  AP_LOGIC(bor, |)
  AP_LOGIC(bxor, ^)
#undef AP_LOGIC
  static bool eq(const A& a, const B& b) {
    // Same width up to 64 bits, opposite signedness: Vitis compares the two values
    // extended to 64 bits. Otherwise: the bit patterns, each extended by its own
    // signedness to max(W1, W2, 32) bits.
    if (W1 == W2 && S1 != S2 && W1 <= 64) return a.w_[0] == b.w_[0];
    constexpr int E = max_(max_(W1, W2), 32);
    constexpr int ne = nwords(E);
    for (int i = 0; i < ne; ++i) {
      u64 d = a.word_(i) ^ b.word_(i);
      if (i == ne - 1) d &= low_mask(E - 64 * (ne - 1));
      if (d) return false;
    }
    return true;
  }
  static bool math_lt(const A& a, const B& b) {
    bool na = a.neg_(), nb = b.neg_();
    if (na != nb) return na;
    constexpr int n = max_(A::N, B::N);
    for (int i = n - 1; i >= 0; --i) {
      u64 x = a.word_(i), y = b.word_(i);
      if (x != y) return x < y;
    }
    return false;
  }
  // Vitis: mixed signedness with a width >= 32 and the unsigned side at least as wide
  // compares like C (a negative signed value is larger than every unsigned one).
  static constexpr bool c_like = S1 != S2 && !(W1 < 32 && W2 < 32) &&
                                 (S1 ? W2 >= W1 : W1 >= W2);
  static bool lt(const A& a, const B& b) {
    if (c_like) {
      if (S1 && a.neg_()) return false;
      if (S2 && b.neg_()) return true;
    }
    return math_lt(a, b);
  }
  static bool gt(const A& a, const B& b) {
    if (c_like) {
      if (S1 && a.neg_()) return true;
      if (S2 && b.neg_()) return false;
    }
    return ops<W2, S2, W1, S1>::math_lt(b, a);
  }
};

}  // namespace ap_detail

// ── the value class ─────────────────────────────────────────────────────────────────────

template <int W, bool S> struct ap_int_base {
  static_assert(W >= 1, "ap_int / ap_uint width must be at least 1");
  static const int width = W;
  static const bool sign_flag = S;
  static constexpr int N = ap_detail::nwords(W);
  typedef typename std::conditional<S, long long, unsigned long long>::type RetType;

  template <int W2, bool S2> struct RType {
    typedef ap_detail::rtype<W, S, W2, S2> R;
    enum {
      mult_w = R::mult_w, mult_s = R::mult_s, plus_w = R::plus_w, plus_s = R::plus_s,
      minus_w = R::minus_w, minus_s = R::minus_s, div_w = R::div_w, div_s = R::div_s,
      mod_w = R::mod_w, mod_s = R::mod_s, logic_w = R::logic_w, logic_s = R::logic_s
    };
    typedef ap_detail::ap_t<R::mult_w, R::mult_s> mult;
    typedef ap_detail::ap_t<R::plus_w, R::plus_s> plus;
    typedef ap_detail::ap_t<R::minus_w, R::minus_s> minus;
    typedef ap_detail::ap_t<R::logic_w, R::logic_s> logic;
    typedef ap_detail::ap_t<R::div_w, R::div_s> div;
    typedef ap_detail::ap_t<R::mod_w, R::mod_s> mod;
    typedef ap_detail::ap_t<W, S> arg1;
    typedef bool reduce;
  };

  // Little-endian 64-bit words holding the value in two's complement over N*64 bits:
  // unsigned values are zero above bit W-1, signed values are sign-extended.
  ap_detail::u64 w_[N] = {};

  // ── representation helpers (public so other widths can use them) ──
  ap_detail::u64 fill_() const {
    return (S && static_cast<ap_detail::i64>(w_[N - 1]) < 0) ? ~0ull : 0ull;
  }
  ap_detail::u64 word_(int i) const { return i < N ? w_[i] : fill_(); }
  bool neg_() const { return S && static_cast<ap_detail::i64>(w_[N - 1]) < 0; }
  void norm_() {
    constexpr int tb = W - 64 * (N - 1);  // bits used in the top word, 1..64
    if (tb < 64) {
      constexpr int sh = (64 - tb) % 64;
      if (S)
        w_[N - 1] = static_cast<ap_detail::u64>(
            static_cast<ap_detail::i64>(w_[N - 1] << sh) >> sh);
      else
        w_[N - 1] &= (~0ull >> sh);
    }
  }
  template <int W2, bool S2> void from_(const ap_int_base<W2, S2>& o) {
    for (int i = 0; i < N; ++i) w_[i] = o.word_(i);
    norm_();
  }
  void from_u64_(ap_detail::u64 lo, bool neg) {
    w_[0] = lo;
    for (int i = 1; i < N; ++i) w_[i] = neg ? ~0ull : 0ull;
    norm_();
  }
  bool bit_(int i) const { return (word_(i >> 6) >> (i & 63)) & 1u; }
  void setbit_(int i, bool v) {
    ap_detail::u64 m = 1ull << (i & 63);
    if (v)
      w_[i >> 6] |= m;
    else
      w_[i >> 6] &= ~m;
    norm_();
  }
  // Shifts by 0 <= k < W within the width (right shift fills with the sign when signed).
  ap_int_base shl_(unsigned k) const {
    ap_int_base r;
    if (N == 1) {
      r.w_[0] = w_[0] << k;
    } else {
      int ws = int(k / 64), bs = int(k % 64);
      for (int i = N - 1; i >= 0; --i) {
        int s = i - ws;
        ap_detail::u64 v = s >= 0 ? (w_[s] << bs) : 0;
        if (bs && s - 1 >= 0) v |= w_[s - 1] >> (64 - bs);
        r.w_[i] = v;
      }
    }
    r.norm_();
    return r;
  }
  ap_int_base shr_(unsigned k) const {
    ap_int_base r;
    if (N == 1) {
      r.w_[0] = S ? static_cast<ap_detail::u64>(static_cast<ap_detail::i64>(w_[0]) >> k)
                  : (w_[0] >> k);
    } else {
      int ws = int(k / 64), bs = int(k % 64);
      for (int i = 0; i < N; ++i) {
        ap_detail::u64 v = word_(i + ws) >> bs;
        if (bs) v |= word_(i + ws + 1) << (64 - bs);
        r.w_[i] = v;
      }
    }
    r.norm_();
    return r;
  }
  // C-integer shift rule: a negative amount shifts the other way; >= W gives 0 (left) or
  // the sign (right).
  ap_int_base shift_c_(bool left, bool neg, ap_detail::u64 mag) const {
    if (neg) left = !left;
    if (mag >= ap_detail::u64(W)) {
      ap_int_base r;
      if (!left && neg_()) r.from_u64_(~0ull, true);
      return r;
    }
    return left ? shl_(unsigned(mag)) : shr_(unsigned(mag));
  }
  // ap-amount rule: the (absolute) amount's low 32 bits, as an unsigned int.
  template <int W2, bool S2>
  ap_int_base shift_ap_(bool left, const ap_int_base<W2, S2>& a) const {
    bool neg = a.neg_();
    ap_int_base<W2, false> sh;
    if (neg) {
      ap_int_base<W2, false> t(a);
      for (int i = 0; i < t.N; ++i) t.w_[i] = ~t.w_[i];
      t.norm_();
      t += 1;
      sh = t;
    } else {
      sh = a;
    }
    return shift_c_(neg ? !left : left, false, sh.w_[0] & 0xFFFFFFFFull);
  }

  // ── construction ──
  ap_int_base() = default;
  ap_int_base(const ap_int_base&) = default;
  ap_int_base& operator=(const ap_int_base&) = default;
  template <int W2, bool S2> ap_int_base(const ap_int_base<W2, S2>& o) { from_(o); }
  template <class T, typename std::enable_if<ap_detail::cint<T>::ok, int>::type = 0>
  ap_int_base(T x) {
    typedef ap_detail::cint<T> C;
    if (C::sign)
      from_u64_(static_cast<ap_detail::u64>(static_cast<long long>(x)),
                static_cast<long long>(x) < 0);
    else
      from_u64_(static_cast<ap_detail::u64>(static_cast<unsigned long long>(x)), false);
  }
  ap_int_base(double d) { from_double_(d); }
  ap_int_base(float f) { from_float_(f); }
  ap_int_base(const char* s) { from_string_(s, 0); }
  ap_int_base(const char* s, signed char radix) { from_string_(s, radix); }
  template <int W2, bool S2> ap_int_base(const ap_range_ref<W2, S2>& r) { from_(r.get()); }
  template <int W2, bool S2> ap_int_base(const ap_bit_ref<W2, S2>& b) {
    from_u64_(b.get() ? 1u : 0u, false);
  }
  template <int W1, class T1, int W2, class T2>
  ap_int_base(const ap_concat_ref<W1, T1, W2, T2>& c) {
    from_(c.get());
  }

  // ── conversions ──
  operator RetType() const { return static_cast<RetType>(w_[0]); }
  bool to_bool() const { return w_[0] != 0; }
  char to_char() const { return static_cast<char>(w_[0]); }
  signed char to_schar() const { return static_cast<signed char>(w_[0]); }
  unsigned char to_uchar() const { return static_cast<unsigned char>(w_[0]); }
  short to_short() const { return static_cast<short>(w_[0]); }
  unsigned short to_ushort() const { return static_cast<unsigned short>(w_[0]); }
  int to_int() const { return static_cast<int>(w_[0]); }
  unsigned to_uint() const { return static_cast<unsigned>(w_[0]); }
  long to_long() const { return static_cast<long>(w_[0]); }
  unsigned long to_ulong() const { return static_cast<unsigned long>(w_[0]); }
  long long to_int64() const { return static_cast<long long>(w_[0]); }
  unsigned long long to_uint64() const { return static_cast<unsigned long long>(w_[0]); }
  double to_double() const {
    if (N == 1)
      return S ? double(static_cast<ap_detail::i64>(w_[0])) : double(w_[0]);
    bool n = neg_();
    ap_int_base<W + 1, true> m(*this);
    if (n) m = -m;
    double r = 0;
    for (int i = m.N - 1; i >= 0; --i) r = r * 18446744073709551616.0 + double(m.w_[i]);
    return n ? -r : r;
  }
  float to_float() const {
    if (N == 1) return S ? float(static_cast<ap_detail::i64>(w_[0])) : float(w_[0]);
    return float(to_double());
  }

  // ── information ──
  int length() const { return W; }
  bool iszero() const {
    for (int i = 0; i < N; ++i)
      if (w_[i]) return false;
    return true;
  }
  bool is_zero() const { return iszero(); }
  bool sign() const { return neg_(); }
  int countLeadingZeros() const {
    for (int i = W - 1; i >= 0; --i)
      if (bit_(i)) return W - 1 - i;
    return W;
  }

  // ── bits ──
  bool test(int i) const {
    assert(i >= 0 && i < W && "position out of range");
    return bit_(i);
  }
  bool get_bit(int i) const { return bit_(i); }
  void set_bit(int i, bool v) { setbit_(i, v); }
  void set(int i) {
    assert(i >= 0 && i < W && "position out of range");
    setbit_(i, true);
  }
  void set(int i, bool v) {
    assert(i >= 0 && i < W && "position out of range");
    setbit_(i, v);
  }
  void clear(int i) {
    assert(i >= 0 && i < W && "position out of range");
    setbit_(i, false);
  }
  void invert(int i) {
    assert(i >= 0 && i < W && "position out of range");
    setbit_(i, !bit_(i));
  }
  template <int W2> void set(const ap_int_base<W2, false>& v) { from_(v); }
  void b_not() {
    for (int i = 0; i < N; ++i) w_[i] = ~w_[i];
    norm_();
  }
  // Vitis rotates with a logical right shift of its storage: above 64 bits a negative
  // value's sign extension in the top word shifts in (kept for agreement).
  ap_int_base lshr_store_(unsigned k) const {
    if (N == 1) {
      ap_int_base<W, false> u(*this);
      return ap_int_base(u.shr_(k));
    }
    ap_int_base r;
    int ws = int(k / 64), bs = int(k % 64);
    for (int i = 0; i < N; ++i) {
      ap_detail::u64 lo = i + ws < N ? w_[i + ws] : 0;
      ap_detail::u64 hi = i + ws + 1 < N ? w_[i + ws + 1] : 0;
      r.w_[i] = bs ? ((lo >> bs) | (hi << (64 - bs))) : lo;
    }
    r.norm_();
    return r;
  }
  ap_int_base& lrotate(int n) {
    assert(n >= 0 && n < W && "shift value out of range");
    if (n == 0) return *this;
    ap_int_base hi = shl_(unsigned(n)), lo = lshr_store_(unsigned(W - n));
    for (int i = 0; i < N; ++i) w_[i] = hi.w_[i] | lo.w_[i];
    norm_();
    return *this;
  }
  ap_int_base& rrotate(int n) {
    assert(n >= 0 && n < W && "shift value out of range");
    if (n == 0) return *this;
    ap_int_base hi = shl_(unsigned(W - n)), lo = lshr_store_(unsigned(n));
    for (int i = 0; i < N; ++i) w_[i] = hi.w_[i] | lo.w_[i];
    norm_();
    return *this;
  }
  ap_int_base& reverse() {
    ap_int_base r;
    for (int i = 0; i < W; ++i)
      if (bit_(i)) r.w_[(W - 1 - i) >> 6] |= 1ull << ((W - 1 - i) & 63);
    r.norm_();
    *this = r;
    return *this;
  }

  ap_bit_ref<W, S> operator[](int i) {
    assert(i >= 0 && i < W && "bit index out of range");
    return ap_bit_ref<W, S>(this, i);
  }
  template <int W2, bool S2> ap_bit_ref<W, S> operator[](const ap_int_base<W2, S2>& i) {
    return (*this)[i.to_int()];
  }
  bool operator[](int i) const {
    assert(i >= 0 && i < W && "bit index out of range");
    return bit_(i);
  }
  template <int W2, bool S2> bool operator[](const ap_int_base<W2, S2>& i) const {
    return (*this)[i.to_int()];
  }
  ap_bit_ref<W, S> bit(int i) { return (*this)[i]; }
  bool bit(int i) const { return (*this)[i]; }

  ap_range_ref<W, S> range(int hi, int lo) const {
    if (hi >= W || lo >= W || hi < 0 || lo < 0) ap_detail::range_error(hi, lo, W);
    return ap_range_ref<W, S>(const_cast<ap_int_base*>(this), hi, lo);
  }
  template <int W2, bool S2, int W3, bool S3>
  ap_range_ref<W, S> range(const ap_int_base<W2, S2>& hi, const ap_int_base<W3, S3>& lo) const {
    return range(hi.to_int(), lo.to_int());
  }
  ap_range_ref<W, S> range() const { return range(W - 1, 0); }
  ap_range_ref<W, S> operator()(int hi, int lo) const { return range(hi, lo); }
  template <int W2, bool S2, int W3, bool S3>
  ap_range_ref<W, S> operator()(const ap_int_base<W2, S2>& hi,
                                const ap_int_base<W3, S3>& lo) const {
    return range(hi.to_int(), lo.to_int());
  }

  template <int W2, bool S2>
  ap_concat_ref<W, ap_int_base, W2, ap_int_base<W2, S2> > concat(
      const ap_int_base<W2, S2>& o) const {
    return ap_concat_ref<W, ap_int_base, W2, ap_int_base<W2, S2> >(
        const_cast<ap_int_base*>(this), const_cast<ap_int_base<W2, S2>*>(&o));
  }

  // ── reductions ──
  bool and_reduce() const {
    for (int i = 0; i < W; ++i)
      if (!bit_(i)) return false;
    return true;
  }
  bool nand_reduce() const { return N == 1 ? !and_reduce() : or_reduce(); }  // sic, > 64 bits
  bool or_reduce() const { return !iszero(); }
  bool nor_reduce() const { return iszero(); }
  bool xor_reduce() const {
    // Vitis counts a negative value's sign extension to 64 bits when W <= 64 (kept).
    ap_detail::u64 x = 0;
    for (int i = 0; i < N; ++i) {
      ap_detail::u64 v = w_[i];
      if (N > 1 && i == N - 1) v &= ap_detail::low_mask(W - 64 * (N - 1));
      x ^= v;
    }
    for (int s = 32; s; s >>= 1) x ^= x >> s;
    return x & 1u;
  }
  bool xnor_reduce() const { return !xor_reduce(); }

  // ── unary ──
  ap_detail::ap_t<W, S> operator+() const { return ap_detail::ap_t<W, S>(*this); }
  typename ap_detail::ops<1, false, W, S>::minus_t operator-() const {
    return ap_detail::ops<1, false, W, S>::sub(ap_int_base<1, false>(0), *this);
  }
  ap_detail::ap_t<W, S> operator~() const {
    ap_detail::ap_t<W, S> r(*this);
    r.b_not();
    return r;
  }
  bool operator!() const { return iszero(); }

  // ── increment / decrement ──
  ap_int_base& operator++() {
    *this += ap_int_base<1, false>(1);
    return *this;
  }
  ap_int_base& operator--() {
    *this -= ap_int_base<1, false>(1);
    return *this;
  }
  const ap_detail::ap_t<W, S> operator++(int) {
    ap_detail::ap_t<W, S> t(*this);
    ++*this;
    return t;
  }
  const ap_detail::ap_t<W, S> operator--(int) {
    ap_detail::ap_t<W, S> t(*this);
    --*this;
    return t;
  }

  // ── compound assignment (result truncated to this width) ──
#define AP_COMPOUND_WORDWISE(OP, BODY)                                                    \
  template <class T, typename std::enable_if<ap_detail::ok_assign_src<T>::value, int>::type = 0> \
  ap_int_base& operator OP(const T& o) {                                                  \
    ap_int_base b(ap_detail::as_ap(o));                                                   \
    BODY;                                                                                 \
    norm_();                                                                              \
    return *this;                                                                         \
  }
  AP_COMPOUND_WORDWISE(+=, {
    ap_detail::u64 c = 0;
    for (int i = 0; i < N; ++i) {
      ap_detail::u64 s = w_[i] + b.w_[i];
      ap_detail::u64 c1 = s < w_[i];
      w_[i] = s + c;
      c = c1 | (w_[i] < s);
    }
  })
  AP_COMPOUND_WORDWISE(-=, {
    ap_detail::u64 br = 0;
    for (int i = 0; i < N; ++i) {
      ap_detail::u64 d = w_[i] - b.w_[i];
      ap_detail::u64 b1 = w_[i] < b.w_[i];
      ap_detail::u64 d2 = d - br;
      br = b1 | (d < br);
      w_[i] = d2;
    }
  })
  AP_COMPOUND_WORDWISE(&=, {
    for (int i = 0; i < N; ++i) w_[i] &= b.w_[i];
  })
  AP_COMPOUND_WORDWISE(|=, {
    for (int i = 0; i < N; ++i) w_[i] |= b.w_[i];
  })
  AP_COMPOUND_WORDWISE(^=, {
    for (int i = 0; i < N; ++i) w_[i] ^= b.w_[i];
  })
#undef AP_COMPOUND_WORDWISE
  template <class T, typename std::enable_if<ap_detail::ok_assign_src<T>::value, int>::type = 0>
  ap_int_base& operator*=(const T& o) {
    ap_int_base b(ap_detail::as_ap(o));
    typedef ap_detail::ops<W, S, W, S> O;
    *this = O::mul_trunc(*this, b);
    return *this;
  }
  template <class T, typename std::enable_if<ap_detail::ok_assign_src<T>::value, int>::type = 0>
  ap_int_base& operator/=(const T& o) {
    from_(ap_detail::div_any(*this, ap_detail::as_ap(o)));
    return *this;
  }
  template <class T, typename std::enable_if<ap_detail::ok_assign_src<T>::value, int>::type = 0>
  ap_int_base& operator%=(const T& o) {
    from_(ap_detail::mod_any(*this, ap_detail::as_ap(o)));
    return *this;
  }
  template <class T, typename std::enable_if<ap_detail::ok_assign_src<T>::value, int>::type = 0>
  ap_int_base& operator<<=(const T& o) {
    *this = shift_ap_(true, ap_detail::as_ap(o));
    return *this;
  }
  template <class T, typename std::enable_if<ap_detail::ok_assign_src<T>::value, int>::type = 0>
  ap_int_base& operator>>=(const T& o) {
    *this = shift_ap_(false, ap_detail::as_ap(o));
    return *this;
  }

  // ── text ──
  std::string to_string(signed char radix = 2, bool sign = S) const {
    if (radix == 2) sign = false;
    return to_string_(radix, radix == 10 ? S : sign);
  }
  std::string to_string_(int radix, bool want_signed) const {
    static const char* lo = "0123456789abcdef";
    static const char* up = "0123456789ABCDEF";
    const char* digits = W <= 64 ? lo : up;
    ap_int_base<W, false> t(*this);
    bool neg = want_signed && neg_();
    if (neg) t = -t;
    if (radix != 2 && radix != 8 && radix != 16) radix = 10;
    if (radix != 10) {
      if (iszero()) {
        if (W > 64) return "0";
        return radix == 2 ? "0b0" : (radix == 8 ? "0o0" : "0x0");
      }
      std::string ds;
      int shift = radix == 16 ? 4 : (radix == 8 ? 3 : 1);
      unsigned ndig = 0, last = 0;
      while (!t.iszero()) {
        last = unsigned(t.w_[0] & unsigned(radix - 1));
        ds.insert(ds.begin(), digits[last]);
        t = t.shr_(unsigned(shift < W ? shift : 0));
        if (shift >= W) t = ap_int_base<W, false>(0);
        ++ndig;
      }
      bool msb = (last >> (shift - 1)) == 1;
      if (ndig * unsigned(shift) < unsigned(W) && !neg && (W > 64 || msb)) ds.insert(0, "0");
      return std::string(neg ? "-" : "") + (radix == 2 ? "0b" : (radix == 8 ? "0o" : "0x")) + ds;
    }
    if (t.iszero()) return neg ? "-0" : "0";
    std::string ds;
    while (!t.iszero()) {
      // divide t by 10, word by word from the top
      ap_detail::u64 rem = 0;
      for (int i = t.N - 1; i >= 0; --i) {
        ap_detail::u64 hi = rem, lo32a = t.w_[i] >> 32, lo32b = t.w_[i] & 0xFFFFFFFFull;
        ap_detail::u64 x = (hi << 32) | lo32a;
        ap_detail::u64 q1 = x / 10;
        rem = x % 10;
        x = (rem << 32) | lo32b;
        ap_detail::u64 q2 = x / 10;
        rem = x % 10;
        t.w_[i] = (q1 << 32) | q2;
      }
      ds.insert(ds.begin(), char('0' + rem));
    }
    return (neg ? "-" : "") + ds;
  }

 private:
  void from_float_bits_(ap_detail::u64 raw, int man_bits, int exp_bits, int bias) {
    // Vitis' C-simulation conversion, kept bit for bit (including, for double, the
    // 25-bit intermediate when 0 < 52 - exponent < 54).
    const int bits = man_bits + exp_bits + 1;
    const bool is_neg = (raw >> (bits - 1)) & 1u;
    const int e = int((raw >> man_bits) & ((1ull << exp_bits) - 1)) - bias;
    const ap_detail::u64 man = (raw & ((1ull << man_bits) - 1)) | (1ull << man_bits);
    *this = ap_int_base(0);
    if ((raw & ~(1ull << (bits - 1))) == 0) return;
    int sh = man_bits - e;
    if (sh == 0) {
      from_u64_(man, false);
    } else if (sh > 0) {
      if (sh < man_bits + 2) {
        ap_detail::u64 v = man >> sh;
        ap_int_base<25, true> t;  // FLOAT_MAN + 2 bits in Vitis, for float and double
        t.from_u64_(v, false);
        from_(t);
      }
    } else {
      sh = -sh;
      if (sh < W) {
        from_u64_(man, false);
        *this = shl_(unsigned(sh));
      }
    }
    if (is_neg) *this = -*this;
  }
  void from_double_(double d) {
    ap_detail::u64 raw;
    std::memcpy(&raw, &d, sizeof raw);
    from_float_bits_(raw, 52, 11, 1023);
  }
  void from_float_(float f) {
    std::uint32_t raw;
    std::memcpy(&raw, &f, sizeof raw);
    from_float_bits_(raw, 23, 8, 127);
  }
  void from_string_(const char* s, int radix) {
    assert(s && "ap_int initialised with a NULL string");
    if (radix == 0) {
      const char* p = s;
      if (*p == '-' || *p == '+') ++p;
      radix = 10;
      if (p[0] == '0') {
        if (p[1] == 'b' || p[1] == 'B') radix = 2;
        else if (p[1] == 'o' || p[1] == 'O') radix = 8;
        else if (p[1] == 'x' || p[1] == 'X') radix = 16;
      }
    }
    bool neg = *s == '-';
    if (neg) ++s;
    if (s[0] == '0' && s[1] && std::strchr("bBoOxXdD", s[1])) s += 2;
    ap_int_base<W, false> acc(0);
    // Up to 64 bits Vitis reads radix 8, 10 and 16 with sscanf (saturating at 2^64 - 1).
    const bool saturate = W <= 64 && radix != 2;
    ap_detail::u64 acc64 = 0;
    bool sat = false;
    for (; *s; ++s) {
      int c = *s, d;
      if (c >= '0' && c <= '9') d = c - '0';
      else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
      else break;
      if (d >= radix) break;
      if (saturate) {
        if (acc64 > (~0ull - ap_detail::u64(d)) / ap_detail::u64(radix)) sat = true;
        acc64 = acc64 * ap_detail::u64(radix) + ap_detail::u64(d);
      } else {
        acc *= radix;
        acc += d;
      }
    }
    if (saturate) acc = ap_int_base<W, false>(sat ? ~0ull : acc64);
    from_(acc);
    if (neg) *this = -*this;
  }
};

// ── ap_int / ap_uint ────────────────────────────────────────────────────────────────────

template <int W> struct ap_int : ap_int_base<W, true> {
  typedef ap_int_base<W, true> Base;
  using Base::Base;
  ap_int() = default;
  ap_int(const ap_int&) = default;
  ap_int& operator=(const ap_int&) = default;
  ap_int(const Base& b) : Base(b) {}
};

template <int W> struct ap_uint : ap_int_base<W, false> {
  typedef ap_int_base<W, false> Base;
  using Base::Base;
  ap_uint() = default;
  ap_uint(const ap_uint&) = default;
  ap_uint& operator=(const ap_uint&) = default;
  ap_uint(const Base& b) : Base(b) {}
};

// ── bit select ──────────────────────────────────────────────────────────────────────────

template <int W, bool S> class ap_bit_ref {
 public:
  ap_int_base<W, S>* d_;
  int i_;
  ap_bit_ref(ap_int_base<W, S>* d, int i) : d_(d), i_(i) {}
  ap_bit_ref(const ap_bit_ref&) = default;

  operator bool() const { return d_->bit_(i_); }
  bool to_bool() const { return d_->bit_(i_); }
  bool get() const { return d_->bit_(i_); }
  int length() const { return 1; }
  bool operator~() const { return !get(); }

  ap_bit_ref& operator=(const ap_bit_ref& o) { return set_(o.get()); }
  template <class T, typename std::enable_if<ap_detail::cint<T>::ok, int>::type = 0>
  ap_bit_ref& operator=(T v) {
    return set_(v != 0);
  }
  ap_bit_ref& operator=(double v) { return set_(v != 0); }
  ap_bit_ref& operator=(float v) { return set_(v != 0); }
  template <int W2, bool S2> ap_bit_ref& operator=(const ap_int_base<W2, S2>& v) {
    return set_(!v.iszero());
  }
  template <int W2, bool S2> ap_bit_ref& operator=(const ap_bit_ref<W2, S2>& v) {
    return set_(v.get());
  }
  template <int W2, bool S2> ap_bit_ref& operator=(const ap_range_ref<W2, S2>& v) {
    return set_(!v.get().iszero());
  }
  template <int W1, class T1, int W2, class T2>
  ap_bit_ref& operator=(const ap_concat_ref<W1, T1, W2, T2>& v) {
    return set_(!v.get().iszero());
  }
  template <int W3> void set(const ap_int_base<W3, false>& v) { set_(!v.iszero()); }

  template <class R> ap_bit_ref& operator&=(const R& r) {
    return set_(get() && ap_int_base<1, false>(ap_detail::as_ap(r)).bit_(0));
  }
  template <class R> ap_bit_ref& operator|=(const R& r) {
    return set_(get() || ap_int_base<1, false>(ap_detail::as_ap(r)).bit_(0));
  }
  template <class R> ap_bit_ref& operator^=(const R& r) {
    return set_(get() != ap_int_base<1, false>(ap_detail::as_ap(r)).bit_(0));
  }
  std::string to_string() const { return get() ? "1" : "0"; }

 private:
  ap_bit_ref& set_(bool v) {
    d_->setbit_(i_, v);
    return *this;
  }
};

// ── range select ────────────────────────────────────────────────────────────────────────

template <int W, bool S> class ap_range_ref {
 public:
  ap_int_base<W, S>* d_;
  int h_, l_;
  static const int ref_width = W;
  ap_range_ref(ap_int_base<W, S>* d, int h, int l) : d_(d), h_(h), l_(l) {}
  ap_range_ref(const ap_range_ref&) = default;

  int length() const { return h_ >= l_ ? h_ - l_ + 1 : l_ - h_ + 1; }
  // The selected bits, in the low bits of an unsigned value of the variable's width
  // (bit order reversed when hi < lo).
  ap_int_base<W, false> get() const {
    ap_int_base<W, false> r(0);
    if (h_ >= l_) {
      ap_int_base<W, false> u(*d_);
      r = u.shr_(unsigned(l_));
      int len = h_ - l_ + 1;
      if (len < W) {
        ap_int_base<W, false> m(0);
        m.b_not();
        m = m.shr_(unsigned(W - len));
        r &= m;
      }
    } else {
      for (int i = 0, j = l_; j >= 0 && j >= h_; --j, ++i)
        if (d_->bit_(j)) r.setbit_(i, true);
    }
    return r;
  }
  template <int W2> void set(const ap_int_base<W2, false>& v) { put_(ap_int_base<W, false>(v)); }
  operator ap_int_base<W, false>() const { return get(); }
  operator unsigned long long() const { return get().to_uint64(); }

  ap_range_ref& operator=(const ap_range_ref& o) {
    put_(o.get());
    return *this;
  }
  template <class T, typename std::enable_if<ap_detail::cint<T>::ok, int>::type = 0>
  ap_range_ref& operator=(T v) {
    put_(ap_int_base<W, false>(v));
    return *this;
  }
  ap_range_ref& operator=(double v) {
    put_(ap_int_base<W, false>(v));
    return *this;
  }
  ap_range_ref& operator=(float v) {
    put_(ap_int_base<W, false>(v));
    return *this;
  }
  ap_range_ref& operator=(const char* v) {
    put_(ap_int_base<W, false>(v));
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator=(const ap_int_base<W2, S2>& v) {
    put_(ap_int_base<W, false>(v));
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator=(const ap_range_ref<W2, S2>& v) {
    put_(ap_int_base<W, false>(v.get()));
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator=(const ap_bit_ref<W2, S2>& v) {
    put_(ap_int_base<W, false>(v.get() ? 1 : 0));
    return *this;
  }
  template <int W1, class T1, int W2, class T2>
  ap_range_ref& operator=(const ap_concat_ref<W1, T1, W2, T2>& v) {
    put_(ap_int_base<W, false>(v.get()));
    return *this;
  }

  // Vitis applies these to the whole variable, not to the selected bits.
  template <int W2, bool S2> ap_range_ref& operator|=(const ap_int_base<W2, S2>& o) {
    *d_ |= o;
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator&=(const ap_int_base<W2, S2>& o) {
    *d_ &= o;
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator^=(const ap_int_base<W2, S2>& o) {
    *d_ ^= o;
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator|=(const ap_range_ref<W2, S2>& o) {
    *d_ |= *o.d_;
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator&=(const ap_range_ref<W2, S2>& o) {
    *d_ &= *o.d_;
    return *this;
  }
  template <int W2, bool S2> ap_range_ref& operator^=(const ap_range_ref<W2, S2>& o) {
    *d_ ^= *o.d_;
    return *this;
  }

  ap_int_base<W, false> operator~() const { return ~get(); }
  ap_int_base<W, false> operator!() const { return ap_int_base<W, false>(get().iszero()); }
  ap_int_base<W, false> operator+() const { return get(); }
  ap_int_base<W, false> operator-() const { return ap_int_base<W, false>(-get()); }

  int to_int() const { return get().to_int(); }
  unsigned to_uint() const { return get().to_uint(); }
  long to_long() const { return get().to_long(); }
  unsigned long to_ulong() const { return get().to_ulong(); }
  long long to_int64() const { return get().to_int64(); }
  unsigned long long to_uint64() const { return get().to_uint64(); }
  bool to_bool() const { return get().to_bool(); }
  // Vitis' loops stop one bit short of the higher index (kept for agreement).
  bool and_reduce() const {
    bool r = true;
    for (int i = lo_(); i != hi_(); ++i) r = r && d_->bit_(i);
    return r;
  }
  bool or_reduce() const {
    bool r = false;
    for (int i = lo_(); i != hi_(); ++i) r = r || d_->bit_(i);
    return r;
  }
  bool xor_reduce() const {
    bool r = false;
    for (int i = lo_(); i != hi_(); ++i) r = r != d_->bit_(i);
    return r;
  }
  std::string to_string(signed char radix = 2) const { return get().to_string(radix); }

 private:
  int lo_() const { return h_ < l_ ? h_ : l_; }
  int hi_() const { return h_ < l_ ? l_ : h_; }
  void put_(const ap_int_base<W, false>& v) {
    if (l_ > h_) {
      for (int i = 0, j = l_; j >= 0 && j >= h_; --j, ++i) d_->setbit_(j, v.bit_(i));
    } else {
      for (int i = 0, j = l_; j <= h_; ++j, ++i) d_->setbit_(j, v.bit_(i));
    }
  }
};

// ── concatenation ───────────────────────────────────────────────────────────────────────

namespace ap_detail {
template <class T> struct elem_store { typedef T type; };  // proxies are held by value
template <int W, bool S> struct elem_store<ap_int_base<W, S> > {
  typedef ap_int_base<W, S>* type;
};
template <int W, bool S> int elem_len(ap_int_base<W, S>* const&) { return W; }
template <int W, bool S> int elem_len(const ap_range_ref<W, S>& r) { return r.length(); }
template <int W, bool S> int elem_len(const ap_bit_ref<W, S>&) { return 1; }
template <int W1, class T1, int W2, class T2>
int elem_len(const ap_concat_ref<W1, T1, W2, T2>& c) {
  return c.length();
}
template <int W, bool S> ap_int_base<W, false> elem_get(ap_int_base<W, S>* const& p) {
  return ap_int_base<W, false>(*p);
}
template <int W, bool S> ap_int_base<W, false> elem_get(const ap_range_ref<W, S>& r) {
  return r.get();
}
template <int W, bool S> ap_int_base<1, false> elem_get(const ap_bit_ref<W, S>& b) {
  return ap_int_base<1, false>(b.get() ? 1 : 0);
}
template <int W1, class T1, int W2, class T2>
ap_int_base<W1 + W2, false> elem_get(const ap_concat_ref<W1, T1, W2, T2>& c) {
  return c.get();
}
template <int W, bool S, int WV> void elem_set(ap_int_base<W, S>* const& p,
                                               const ap_int_base<WV, false>& v) {
  p->from_(v);
}
template <int W, bool S, int WV> void elem_set(ap_range_ref<W, S>& r,
                                               const ap_int_base<WV, false>& v) {
  r.set(v);
}
template <int W, bool S, int WV> void elem_set(ap_bit_ref<W, S>& b,
                                               const ap_int_base<WV, false>& v) {
  b.set(v);
}
template <int W1, class T1, int W2, class T2, int WV>
void elem_set(ap_concat_ref<W1, T1, W2, T2>& c, const ap_int_base<WV, false>& v) {
  c.set(v);
}
// Concatenation element type and stored handle of an operand of operator,.
template <class T, int K = kind<T>::value> struct elem;
template <class T> struct elem<T, K_AP> {
  template <int W, bool S> static ap_int_base<W, S> base_of(const ap_int_base<W, S>*);
  typedef decltype(base_of(static_cast<const T*>(nullptr))) type;
  static constexpr int width = type::width;
  static typename elem_store<type>::type handle(const T& x) {
    return const_cast<type*>(static_cast<const type*>(&x));
  }
};
template <class T> struct elem<T, K_RANGE> {
  typedef T type;
  static constexpr int width = T::ref_width;
  static T handle(const T& x) { return x; }
};
template <class T> struct elem<T, K_BIT> {
  typedef T type;
  static constexpr int width = 1;
  static T handle(const T& x) { return x; }
};
template <class T> struct elem<T, K_CONCAT> {
  typedef T type;
  static constexpr int width = T::WR;
  static T handle(const T& x) { return x; }
};
}  // namespace ap_detail

template <int W1, class T1, int W2, class T2> class ap_concat_ref {
 public:
  enum { _AP_WR = W1 + W2 };
  static constexpr int WR = W1 + W2;
  typename ap_detail::elem_store<T1>::type a_;
  typename ap_detail::elem_store<T2>::type b_;
  ap_concat_ref(typename ap_detail::elem_store<T1>::type a,
                typename ap_detail::elem_store<T2>::type b)
      : a_(a), b_(b) {}
  ap_concat_ref(const ap_concat_ref&) = default;

  int length() const { return ap_detail::elem_len(a_) + ap_detail::elem_len(b_); }
  ap_int_base<WR, false> get() const {
    int l2 = ap_detail::elem_len(b_);
    ap_int_base<WR, false> hi(ap_detail::elem_get(a_));
    ap_int_base<WR, false> lo(ap_detail::elem_get(b_));
    return ap_int_base<WR, false>(hi.shl_(unsigned(l2)) | lo);
  }
  template <int W3> void set(const ap_int_base<W3, false>& val) {
    ap_int_base<WR, false> v(val);
    int l1 = ap_detail::elem_len(a_), l2 = ap_detail::elem_len(b_);
    ap_int_base<WR, false> m1(0), m2(0);
    m1.b_not();
    m2.b_not();
    if (l1 < WR) m1 = m1.shr_(unsigned(WR - l1));
    if (l2 < WR) m2 = m2.shr_(unsigned(WR - l2));
    ap_int_base<WR, false> p1 = v.shr_(unsigned(l2)) & m1;
    ap_int_base<WR, false> p2 = v & m2;
    ap_detail::elem_set(a_, ap_int_base<W1, false>(p1));
    ap_detail::elem_set(b_, ap_int_base<W2, false>(p2));
  }
  operator ap_int_base<WR, false>() const { return get(); }
  operator unsigned long long() const { return get().to_uint64(); }

  ap_concat_ref& operator=(const ap_concat_ref& o) {
    set(o.get());
    return *this;
  }
  template <int W3, bool S3> ap_concat_ref& operator=(const ap_int_base<W3, S3>& v) {
    set(ap_int_base<WR, false>(v));
    return *this;
  }
  template <class T, typename std::enable_if<ap_detail::cint<T>::ok, int>::type = 0>
  ap_concat_ref& operator=(T v) {
    set(ap_int_base<WR, false>(v));
    return *this;
  }
  template <int W3, bool S3> ap_concat_ref& operator=(const ap_range_ref<W3, S3>& v) {
    set(ap_int_base<WR, false>(v.get()));
    return *this;
  }
  template <int W3, bool S3> ap_concat_ref& operator=(const ap_bit_ref<W3, S3>& v) {
    set(ap_int_base<WR, false>(v.get() ? 1 : 0));
    return *this;
  }
  template <int W3, class T3, int W4, class T4>
  ap_concat_ref& operator=(const ap_concat_ref<W3, T3, W4, T4>& v) {
    set(ap_int_base<WR, false>(v.get()));
    return *this;
  }
};

// ── operations ──────────────────────────────────────────────────────────────────────────

namespace ap_detail {

template <int W, bool S> const ap_int_base<W, S>& as_ap(const ap_int_base<W, S>& x) { return x; }
template <int W, bool S> ap_int_base<W, false> as_ap(const ap_range_ref<W, S>& r) {
  return r.get();
}
template <int W, bool S> ap_int_base<1, false> as_ap(const ap_bit_ref<W, S>& b) {
  return ap_int_base<1, false>(b.get() ? 1 : 0);
}
template <int W1, class T1, int W2, class T2>
ap_int_base<W1 + W2, false> as_ap(const ap_concat_ref<W1, T1, W2, T2>& c) {
  return c.get();
}
template <class T, typename std::enable_if<cint<T>::ok, int>::type>
ap_int_base<cint<T>::width, cint<T>::sign> as_ap(const T& x) {
  return ap_int_base<cint<T>::width, cint<T>::sign>(x);
}
template <class T>
using ap_of = typename std::decay<decltype(as_ap(std::declval<const T&>()))>::type;

template <int W1, bool S1, int W2, bool S2>
typename ops<W1, S1, W2, S2>::quot_t div_any(const ap_int_base<W1, S1>& a,
                                            const ap_int_base<W2, S2>& b) {
  return ops<W1, S1, W2, S2>::div(a, b);
}
template <int W1, bool S1, int W2, bool S2>
typename ops<W1, S1, W2, S2>::mod_t mod_any(const ap_int_base<W1, S1>& a,
                                            const ap_int_base<W2, S2>& b) {
  return ops<W1, S1, W2, S2>::mod(a, b);
}

template <class T> struct range_sign {
  static constexpr bool value = false;
};
template <int W, bool S> struct range_sign<ap_range_ref<W, S> > {
  static constexpr bool value = S;
};
template <class A, class B> struct rt_types {
  static constexpr int ka = kind<A>::value, kb = kind<B>::value;
  typedef ap_of<A> VA;
  typedef ap_of<B> VB;
  typedef typename std::remove_cv<typename std::remove_reference<A>::type>::type DA;
  typedef typename std::remove_cv<typename std::remove_reference<B>::type>::type DB;
  static constexpr bool sa = (ka == K_RANGE && kb == K_AP) ? range_sign<DA>::value : VA::sign_flag;
  static constexpr bool sb = (kb == K_RANGE && ka == K_AP) ? range_sign<DB>::value : VB::sign_flag;
  static constexpr bool swap = ka == K_CINT && kb == K_AP;
  typedef typename std::conditional<swap, ops<VB::width, VB::sign_flag, VA::width, VA::sign_flag>,
                                    ops<VA::width, sa, VB::width, sb> >::type O;  // names the type
  typedef ops<VA::width, VA::sign_flag, VB::width, VB::sign_flag> V;               // computes
};

// Shift of an operand by another one, with the rule Vitis applies to that pair.
template <class A, class B> struct shifter {
  typedef ap_of<A> LA;
  typedef typename std::remove_cv<typename std::remove_reference<A>::type>::type DA;
  static constexpr bool rs = kind<A>::value == K_RANGE && kind<B>::value == K_AP
                                 ? range_sign<DA>::value
                                 : LA::sign_flag;
  typedef ap_t<LA::width, rs> result;
  static result run(bool left, const A& a, const B& b) {
    constexpr int ka = kind<A>::value, kb = kind<B>::value;
    LA x(as_ap(a));
    if constexpr (kb == K_CINT && ka == K_AP) {  // C rule on the amount itself
      return result(x.shift_c_(left, cint_neg(b), cint_mag(b)));
    } else if constexpr (kb == K_CINT && ka == K_CONCAT) {  // Vitis converts it to int
      int k = static_cast<int>(cint_val(b));
      return result(x.shift_c_(left, k < 0, k < 0 ? u64(0) - u64(i64(k)) : u64(k)));
    } else {
      return result(x.shift_ap_(left, as_ap(b)));
    }
  }
  template <class T> static long long cint_val(const T& v) { return (long long)v; }
  template <class T> static bool cint_neg(const T& v) {
    return cint<T>::sign && static_cast<long long>(v) < 0;
  }
  template <class T> static u64 cint_mag(const T& v) {
    if (cint_neg(v)) return u64(0) - static_cast<u64>(static_cast<long long>(v));
    return cint<T>::sign ? static_cast<u64>(static_cast<long long>(v))
                         : static_cast<u64>(static_cast<unsigned long long>(v));
  }
};


}  // namespace ap_detail

// Free binary operators: one template per operator, enabled for the operand pairs Vitis
// gives ap semantics. The value is computed from the operands' ap values; the result type
// is named as Vitis names it (C integer on the left: from the ap operand's side; a range
// select next to an ap value: with the range's variable's signedness).
#define AP_BIN(OP, CHECK, FN, RT)                                                       \
  template <class A, class B,                                                           \
            typename std::enable_if<ap_detail::CHECK<A, B>::value, int>::type = 0>      \
  inline typename ap_detail::rt_types<A, B>::O::RT operator OP(const A& a, const B& b) { \
    typedef ap_detail::rt_types<A, B> T;                                                \
    return typename T::O::RT(T::V::FN(ap_detail::as_ap(a), ap_detail::as_ap(b)));       \
  }
AP_BIN(+, ok_arith, add, plus_t)
AP_BIN(-, ok_arith, sub, minus_t)
AP_BIN(*, ok_arith, mul, mult_t)
AP_BIN(/, ok_arith, div, quot_t)
AP_BIN(%, ok_arith, mod, mod_t)
AP_BIN(&, ok_logic, band, logic_t)
AP_BIN(|, ok_logic, bor, logic_t)
AP_BIN(^, ok_logic, bxor, logic_t)
#undef AP_BIN

// ap & | ^ concatenation: Vitis returns max(width) bits with the ap value's signedness.
#define AP_BIN_CONCAT(OP, FN)                                                                 \
  template <class A, class B,                                                                 \
            typename std::enable_if<ap_detail::ok_logic_concat<A, B>::value, int>::type = 0>  \
  inline ap_detail::ap_t<ap_detail::max_(ap_detail::ap_of<A>::width, ap_detail::ap_of<B>::width), \
                         ap_detail::ap_of<A>::sign_flag>                                      \
  operator OP(const A& a, const B& b) {                                                       \
    typedef ap_detail::ops<ap_detail::ap_of<A>::width, ap_detail::ap_of<A>::sign_flag,        \
                           ap_detail::ap_of<B>::width, false> O;                              \
    return ap_detail::ap_t<ap_detail::max_(ap_detail::ap_of<A>::width,                         \
                                           ap_detail::ap_of<B>::width),                        \
                           ap_detail::ap_of<A>::sign_flag>(                                   \
        O::FN(ap_detail::as_ap(a), ap_detail::as_ap(b)));                                     \
  }
AP_BIN_CONCAT(&, band)
AP_BIN_CONCAT(|, bor)
AP_BIN_CONCAT(^, bxor)
#undef AP_BIN_CONCAT

#define AP_REL(OP, EXPR)                                                                     \
  template <class A, class B,                                                                \
            typename std::enable_if<ap_detail::ok_rel<A, B>::value, int>::type = 0>          \
  inline bool operator OP(const A& a, const B& b) {                                          \
    typedef ap_detail::ops<ap_detail::ap_of<A>::width, ap_detail::ap_of<A>::sign_flag,       \
                           ap_detail::ap_of<B>::width, ap_detail::ap_of<B>::sign_flag> O;    \
    const auto& x = ap_detail::as_ap(a);                                                     \
    const auto& y = ap_detail::as_ap(b);                                                     \
    return EXPR;                                                                             \
  }
AP_REL(==, O::eq(x, y))
AP_REL(!=, !O::eq(x, y))
AP_REL(<, O::lt(x, y))
AP_REL(>=, !O::lt(x, y))
AP_REL(>, O::gt(x, y))
AP_REL(<=, !O::gt(x, y))
#undef AP_REL

// Comparisons with floating point go through to_double(), as in Vitis.
#define AP_REL_FP(OP)                                                                      \
  template <int W, bool S> inline bool operator OP(const ap_int_base<W, S>& a, double b) { \
    return a.to_double() OP b;                                                             \
  }                                                                                        \
  template <int W, bool S> inline bool operator OP(double a, const ap_int_base<W, S>& b) { \
    return a OP b.to_double();                                                             \
  }                                                                                        \
  template <int W, bool S> inline bool operator OP(const ap_int_base<W, S>& a, float b) {  \
    return a.to_double() OP b;                                                             \
  }                                                                                        \
  template <int W, bool S> inline bool operator OP(float a, const ap_int_base<W, S>& b) {  \
    return a OP b.to_double();                                                             \
  }
AP_REL_FP(==)
AP_REL_FP(!=)
AP_REL_FP(<)
AP_REL_FP(<=)
AP_REL_FP(>)
AP_REL_FP(>=)
#undef AP_REL_FP

template <class A, class B,
          typename std::enable_if<ap_detail::ok_shift<A, B>::value, int>::type = 0>
inline typename ap_detail::shifter<A, B>::result operator<<(const A& a, const B& b) {
  return ap_detail::shifter<A, B>::run(true, a, b);
}
template <class A, class B,
          typename std::enable_if<ap_detail::ok_shift<A, B>::value, int>::type = 0>
inline typename ap_detail::shifter<A, B>::result operator>>(const A& a, const B& b) {
  return ap_detail::shifter<A, B>::run(false, a, b);
}

// Compound arithmetic on a named range or bit select (Vitis takes them by lvalue).
#define AP_REF_COMPOUND(OP, BINOP)                                                   \
  template <int W1, bool S1, int W2, bool S2>                                        \
  inline ap_range_ref<W1, S1>& operator OP(ap_range_ref<W1, S1>& r,                  \
                                          const ap_int_base<W2, S2>& v) {            \
    ap_int_base<W1, false> t(r.get());                                               \
    t BINOP v;                                                                       \
    r = t;                                                                           \
    return r;                                                                        \
  }                                                                                  \
  template <int W1, bool S1, int W2, bool S2>                                        \
  inline ap_bit_ref<W1, S1>& operator OP(ap_bit_ref<W1, S1>& r,                      \
                                        const ap_int_base<W2, S2>& v) {              \
    ap_int_base<1, false> t(r.get() ? 1 : 0);                                        \
    t BINOP v;                                                                       \
    r = t;                                                                           \
    return r;                                                                        \
  }
AP_REF_COMPOUND(+=, +=)
AP_REF_COMPOUND(-=, -=)
AP_REF_COMPOUND(*=, *=)
AP_REF_COMPOUND(/=, /=)
AP_REF_COMPOUND(%=, %=)
AP_REF_COMPOUND(<<=, <<=)
AP_REF_COMPOUND(>>=, >>=)
#undef AP_REF_COMPOUND

// Concatenation of ap values, range and bit selects and other concatenations: an
// assignable reference whose width is the sum of the operands' (a range counts as its
// variable's width; its value uses the selected length).
template <class A, class B,
          typename std::enable_if<ap_detail::ok_concat<A, B>::value, int>::type = 0>
inline ap_concat_ref<ap_detail::elem<A>::width, typename ap_detail::elem<A>::type,
                     ap_detail::elem<B>::width, typename ap_detail::elem<B>::type>
operator,(const A& a, const B& b) {
  return ap_concat_ref<ap_detail::elem<A>::width, typename ap_detail::elem<A>::type,
                       ap_detail::elem<B>::width, typename ap_detail::elem<B>::type>(
      ap_detail::elem<A>::handle(a), ap_detail::elem<B>::handle(b));
}

// Concatenation with a C integer (a value, not a reference), as Vitis computes it.
template <class A, class B,
          typename std::enable_if<ap_detail::ok_concat<A, B>::with_int &&
                                      ap_detail::kind<B>::value == ap_detail::K_CINT,
                                  int>::type = 0>
inline ap_uint<ap_detail::elem<A>::width + ap_detail::cint<B>::width> operator,(const A& a,
                                                                                const B& b) {
  constexpr int WA = ap_detail::elem<A>::width, WI = ap_detail::cint<B>::width;
  typedef ap_int_base<WA + WI, false> R;
  R hi(ap_detail::as_ap(a));
  if (ap_detail::kind<A>::value == ap_detail::K_AP)
    hi = R(ap_int_base<WA, false>(ap_detail::as_ap(a)));
  R lo(ap_int_base<WI, false>(ap_detail::as_ap(b)));
  if (ap_detail::kind<A>::value == ap_detail::K_CONCAT && ap_detail::cint<B>::sign)
    lo = R(ap_int_base<WA + WI, true>(ap_detail::as_ap(b)));  // sign spreads over all bits
  return ap_uint<WA + WI>(hi.shl_(unsigned(WI)) | lo);
}
template <class A, class B,
          typename std::enable_if<ap_detail::ok_concat<A, B>::with_int &&
                                      ap_detail::kind<A>::value == ap_detail::K_CINT,
                                  int>::type = 0>
inline ap_uint<ap_detail::cint<A>::width + ap_detail::elem<B>::width> operator,(const A& a,
                                                                                const B& b) {
  constexpr int WB = ap_detail::elem<B>::width, WI = ap_detail::cint<A>::width;
  typedef ap_int_base<WB + WI, false> R;
  R hi(ap_detail::as_ap(a));  // extended by the C type's signedness
  int len = ap_detail::kind<B>::value == ap_detail::K_AP
                ? WB
                : ap_detail::elem_len(ap_detail::elem<B>::handle(b));
  R lo(ap_int_base<WB, false>(ap_detail::as_ap(b)));
  return ap_uint<WB + WI>(hi.shl_(unsigned(len)) | lo);
}

template <int W, bool S>
inline std::ostream& operator<<(std::ostream& os, const ap_int_base<W, S>& x) {
  std::ios_base::fmtflags ff = std::cout.flags();  // sic: Vitis reads std::cout's flags
  if (ff & std::cout.hex)
    os << x.to_string(16);
  else if (ff & std::cout.oct)
    os << x.to_string(8);
  else
    os << x.to_string(10);
  return os;
}
template <int W, bool S>
inline std::ostream& operator<<(std::ostream& os, const ap_range_ref<W, S>& x) {
  return os << x.get();
}
template <int W, bool S>
inline std::ostream& operator<<(std::ostream& os, const ap_bit_ref<W, S>& x) {
  return os << x.get();
}

#endif  // HLS_COMPAT_APINT_H
