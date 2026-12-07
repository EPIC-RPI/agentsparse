// Differential test of hls_compat_apint.h against Vitis HLS's own <ap_int.h>.
//
// Built twice from this one source: with -DUSE_SHIM against hls_compat_apint.h, and
// without it against the Vitis include directory. From a fixed seed it runs random
// operations over many width and signedness pairs and prints one line per result; the
// printer reads results only bit by bit (x[i]) and through T::width / T::sign_flag, so it
// behaves the same for both implementations. The two outputs must be identical, except
// on lines the Vitis build marks "vitis-div-bug" (see emit_div). -DNPARTS=n -DPART=k
// builds the k-th of n parts of the cases, so that the parts compile in parallel.
#define AP_INT_MAX_W 4096
#ifdef USE_SHIM
#include "hls_compat_apint.h"
#else
#include <ap_int.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <type_traits>

static char g_ctx[96];
static unsigned long long g_lines = 0;

struct Rng {
  std::uint64_t s;
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int below(int n) { return int(next() % std::uint64_t(n)); }
};

template <class T> void emit(const char* tag, const T& x) {
  const int w = T::width;
  std::string hex;
  for (int d = (w + 3) / 4 - 1; d >= 0; --d) {
    int v = 0;
    for (int b = 3; b >= 0; --b) {
      int i = d * 4 + b;
      if (i < w && x[i]) v |= 1 << b;
    }
    hex += "0123456789abcdef"[v];
  }
  std::printf("%s %s w=%d s=%d %s\n", g_ctx, tag, w, int(T::sign_flag), hex.c_str());
  ++g_lines;
}
template <class T> void emit_c(const char* tag, T v) {  // a C scalar: its type and bits
  std::printf("%s %s c%d%c %llx\n", g_ctx, tag, int(sizeof(T)), T(-1) < T(0) ? 's' : 'u',
              (unsigned long long)v & (sizeof(T) == 8 ? ~0ull : ((1ull << (8 * sizeof(T))) - 1)));
  ++g_lines;
}
void emit_b(const char* tag, bool v) {
  std::printf("%s %s b %d\n", g_ctx, tag, int(v));
  ++g_lines;
}
void emit_d(const char* tag, double v) {
  std::printf("%s %s d %a\n", g_ctx, tag, v);
  ++g_lines;
}
void emit_s(const char* tag, const std::string& v) {
  std::printf("%s %s str %s\n", g_ctx, tag, v.c_str());
  ++g_lines;
}

// Width and signedness of an operand as the ap operators see it.
template <class T, bool = std::is_integral<T>::value> struct wsig {
  static constexpr int w = T::width;
  static constexpr bool s = T::sign_flag;
};
template <class T> struct wsig<T, true> {
  static constexpr int w = std::is_same<T, bool>::value ? 1 : int(sizeof(T) * 8);
  static constexpr bool s = std::is_signed<T>::value;
};

// Vitis HLS 2023.2 C simulation divides values wider than 64 bits with a long-division
// routine that returns wrong results for some operands (near-all-ones divisors, say). So
// before printing a quotient or remainder, check the implementation's own unsigned
// division on the magnitudes this operation divides (Vitis divides in M bits, signed or
// on M-bit patterns): quotient * divisor + remainder == dividend, remainder < divisor.
// Where that fails, the line says "vitis-div-bug" instead and is not compared.
template <class X, class Y> struct divi {
  static constexpr int W1 = wsig<X>::w, W2 = wsig<Y>::w;
  static constexpr bool S1 = wsig<X>::s, S2 = wsig<Y>::s;
  static constexpr bool any = S1 || S2;
  static constexpr int M = (W1 + any > W2 + any) ? W1 + any : W2 + any;
  static constexpr bool SP = W1 > W2 ? S1 : (W2 > W1 ? S2 : any);
  static constexpr bool div_signed = SP;
  static constexpr bool mod_signed = SP && (W1 <= 64 ? any : S1);
};
template <int M, class X> ap_uint<M + 1> magnitude(const X& x, bool signed_op) {
  if (signed_op) {
    ap_int<M + 2> v = x;
    if (v < 0) v = -v;
    return ap_uint<M + 1>(v);
  }
  ap_uint<M> pattern = x;
  return ap_uint<M + 1>(pattern);
}
template <class X, class Y> bool division_consistent(const X& x, const Y& y, bool is_mod) {
  typedef divi<X, Y> D;
  if constexpr (D::M <= 64) {
    return true;  // native 64-bit division in both implementations
  } else {
    constexpr int M = D::M;
    typedef ap_uint<M + 1> U;
    typedef ap_uint<2 * M + 4> V;
    bool so = is_mod ? D::mod_signed : D::div_signed;
    U a = magnitude<M>(x, so), b = magnitude<M>(y, so);
    U q = a / b, m = a % b;
    V chk = V(q) * V(b) + V(m);
    return chk == V(a) && m < b;
  }
}
template <class R, class X, class Y>
void emit_div(const char* tag, const R& res, const X& x, const Y& y, bool is_mod) {
  if (!division_consistent(x, y, is_mod)) {
    std::printf("%s %s vitis-div-bug\n", g_ctx, tag);
    ++g_lines;
    return;
  }
  emit(tag, res);
}

template <class T> bool all_zero(const T& x) {
  for (int i = 0; i < T::width; ++i)
    if (x[i]) return false;
  return true;
}

// A random value of an ap type, set bit by bit: random bits, small positive and negative
// values, the extremes, zero and one.
template <class T> T rnd_ap(Rng& r) {
  T x = 0;
  const int w = T::width;
  const int mode = r.below(11);
  for (int i = 0; i < w; ++i) {
    bool b;
    switch (mode) {
      case 4: b = i < 5 ? (r.next() & 1) : false; break;
      case 5: b = i < 5 ? (r.next() & 1) : true; break;
      case 6: b = i == w - 1; break;
      case 7: b = i != w - 1; break;
      case 8: b = true; break;
      case 9: b = i == 0; break;
      case 10: b = false; break;
      default: b = r.next() & 1; break;
    }
    x.set_bit(i, b);
  }
  return x;
}
long long rnd_ll(Rng& r) {
  switch (r.below(8)) {
    case 0: return (long long)(r.next() % 17) - 8;
    case 1: return (long long)0x8000000000000000ull;
    case 2: return 0x7FFFFFFFFFFFFFFFll;
    case 3: return (long long)(r.next() % 200) - 100;
    case 4: return (long long)(int)r.next();
    default: return (long long)r.next();
  }
}
int rnd_i(Rng& r) { return r.below(3) == 0 ? int(r.next()) : int(rnd_ll(r) % 1000); }
int nz_i(Rng& r) {
  int v = rnd_i(r);
  return v ? v : 3;
}
template <class T> T nz_ap(Rng& r) {
  T v = rnd_ap<T>(r);
  if (all_zero(v)) v.set_bit(0, true);
  return v;
}
double rnd_double(Rng& r) {
  double m = double(r.next() >> 11) / 9007199254740992.0;  // [0, 1)
  int e = r.below(140) - 10;
  double v = m;
  for (int i = 0; i < e; ++i) v *= 2;
  if (r.below(4) == 0) v = double(int(r.next() % 1000)) + 0.25 * r.below(4);
  return r.next() & 1 ? -v : v;
}

// ── operations on one type and C integers ──────────────────────────────────────────────

enum Ev { EV_FIVE = 5, EV_BIG = 0x7FFFFFF0 };

template <int W, bool S> struct T_ { typedef ap_uint<W> type; };
template <int W> struct T_<W, true> { typedef ap_int<W> type; };

template <int W, bool S> void run_single(Rng& r, int iters) {
  typedef typename T_<W, S>::type A;
  for (int it = 0; it < iters; ++it) {
    std::snprintf(g_ctx, sizeof g_ctx, "%c%d#%d", S ? 's' : 'u', W, it);
    const A a = rnd_ap<A>(r);
    int i = rnd_i(r);
    unsigned u = unsigned(r.next());
    long long ll = rnd_ll(r);
    unsigned long long ull = r.next();
    short sh = short(r.next());
    char ch = char(r.next());
    emit("a", a);
    emit("a+i", a + i);
    emit("i+a", i + a);
    emit("a-u", a - u);
    emit("u-a", u - a);
    emit("a*ll", a * ll);
    emit("ll*a", ll * a);
    emit("a*ull", a * ull);
    { int d = nz_i(r); emit_div("a/i", a / d, a, d, false); }
    emit_div("a/u", a / (u | 1u), a, u | 1u, false);
    if (!all_zero(a)) {
      emit_div("i/a", i / a, i, a, false);
      emit_div("ll%a", ll % a, ll, a, true);
      emit_div("ull/a", ull / a, ull, a, false);
    }
    { int d = nz_i(r); emit_div("a%i", a % d, a, d, true); }
    emit_div("a%ull", a % (ull | 1ull), a, ull | 1ull, true);
    emit("a&i", a & i);
    emit("a|ull", a | ull);
    emit("a^sh", a ^ sh);
    emit("ch+a", ch + a);
    emit("a+true", a + true);
    emit("a-ll", a - ll);
    emit("a+enum", a + EV_FIVE); emit("enum*a", EV_BIG * a); emit_b("a==enum", a == EV_FIVE);
    { A t = EV_BIG; emit("A(enum)", t); }
    // compound with C integers
    { A t = a; t += i; emit("+=i", t); }
    { A t = a; t -= ll; emit("-=ll", t); }
    { A t = a; t *= u; emit("*=u", t); }
    { A t = a; int d = nz_i(r); t /= d; emit_div("/=i", t, a, d, false); }
    { A t = a; int d = nz_i(r); t %= d; emit_div("%=i", t, a, d, true); }
    { A t = a; t &= ull; emit("&=ull", t); }
    { A t = a; t |= i; emit("|=i", t); }
    { A t = a; t ^= ll; emit("^=ll", t); }
    // comparisons with C integers
    emit_b("a==i", a == i); emit_b("a!=u", a != u); emit_b("a<i", a < i);
    emit_b("a<=u", a <= u); emit_b("a>ll", a > ll); emit_b("a>=ull", a >= ull);
    emit_b("i<a", i < a); emit_b("u>a", u > a); emit_b("ll<=a", ll <= a);
    emit_b("a<0", a < 0); emit_b("a<0u", a < 0u); emit_b("a==-1", a == -1);
    emit_b("a==true", a == true); emit_b("a>ch", a > ch);
    // shifts by C integers (left type kept; negative amounts reverse; >= W saturates)
    int k = r.below(2 * W + 9) - W - 4;
    emit("a<<k", a << k); emit("a>>k", a >> k);
    emit("a<<uk", a << unsigned(k < 0 ? -k : k)); emit("a>>uk", a >> unsigned(k < 0 ? -k : k));
    emit("a<<llk", a << (long long)k); emit("a>>bigll", a >> (long long)(1ll << 33));
    emit("a<<bigull", a << (unsigned long long)((1ull << 32) + 1));
    { A t = a; t <<= k; emit("<<=k", t); }
    { A t = a; t >>= k; emit(">>=k", t); }
    { A t = a; t <<= (unsigned long long)((1ull << 32) + 1); emit("<<=bigull", t); }
    { A t = a; t >>= (long long)((1ll << 32) + 2); emit(">>=bigll", t); }
    // shifts by ap amounts
    ap_int<8> ks = k;
    ap_uint<8> ku = (unsigned)(k < 0 ? -k : k);
    ap_uint<40> kbig = (unsigned long long)((1ull << 32) + (unsigned)(k < 0 ? -k : k));
    emit("a<<ks", a << ks); emit("a>>ks", a >> ks);
    emit("a<<ku", a << ku); emit("a>>ku", a >> ku);
    emit("a<<kbig", a << kbig); emit("a>>kbig", a >> kbig);
    { A t = a; t <<= ks; emit("<<=ks", t); }
    { A t = a; t >>= ku; emit(">>=ku", t); }
    // unary, increment
    emit("-a", -a); emit("~a", ~a); emit("+a", +a); emit_b("!a", !a);
    { A t = a; ++t; emit("++a", t); }
    { A t = a; A p = t++; emit("a++old", p); emit("a++new", t); }
    { A t = a; --t; emit("--a", t); }
    { A t = a; A p = t--; emit("a--old", p); emit("a--new", t); }
    // conversions
    emit_c("to_int", a.to_int()); emit_c("to_uint", a.to_uint());
    emit_c("to_int64", a.to_int64()); emit_c("to_uint64", a.to_uint64());
    emit_c("to_long", a.to_long()); emit_c("to_ulong", a.to_ulong());
    emit_c("to_char", a.to_char()); emit_c("to_short", a.to_short());
    emit_b("to_bool", a.to_bool());
    { long long c = a; emit_c("impl_ll", c); }
    { unsigned long long c = a; emit_c("impl_ull", c); }
    emit_c("cast_u", (unsigned)a);
    emit_b("ctx_bool", a ? true : false);
    emit_c("length", a.length());
    emit_c("to_uchar", a.to_uchar()); emit_c("to_schar", a.to_schar());
    emit_c("to_ushort", a.to_ushort());
    emit_d("a*0.5", a * 0.5); emit_d("a+1.25f", a + 1.25f);
    if constexpr (W <= 64) {
      emit_d("to_double", a.to_double()); emit_d("to_float", a.to_float());
      emit_b("a<1.5", a < 1.5); emit_b("a>=-2.0f", a >= -2.0f);
    }
    { std::ostringstream os; os << a; emit_s("ostream", os.str()); }
    // construction from C types, float, double, strings
    { A t = i; emit("A(i)", t); }
    { A t = u; emit("A(u)", t); }
    { A t = ll; emit("A(ll)", t); }
    { A t = ull; emit("A(ull)", t); }
    { A t = sh; emit("A(sh)", t); }
    { A t = ch; emit("A(ch)", t); }
    { A t = true; emit("A(true)", t); }
    { double d = rnd_double(r); A t = d; emit("A(d)", t); }
    { float f = float(rnd_double(r)); A t = f; emit("A(f)", t); }
    {
      // Vitis asserts on hex strings wider than the variable above 64 bits; up to 64 bits it
      // reads them with sscanf, which saturates past 16 digits.
      char buf[300];
      int nd = 1 + r.below(W > 64 ? W / 4 + 1 : 18);
      int p = 0;
      if (r.below(2)) buf[p++] = '-';
      buf[p++] = '0';
      buf[p++] = 'x';
      buf[p++] = "123456789abcdef"[r.below(15)];
      for (int d = 1; d < nd; ++d) buf[p++] = "0123456789abcdefABCDEF"[r.below(22)];
      buf[p] = 0;
      A t(buf);
      emit("A(hexstr)", t);
      std::snprintf(buf, sizeof buf, "%lld", rnd_ll(r));
      A t2(buf);
      emit("A(decstr)", t2);
    }
    // bits
    int bi = r.below(W);
    emit_b("a[i]", a[bi]); emit_b("test", a.test(bi)); emit_b("get_bit", a.get_bit(bi));
    { A t = a; t[bi] = int(r.below(3)); emit("[i]=v", t); }
    { A t = a; t.set_bit(bi, r.below(2)); emit("set_bit", t); }
    { A t = a; t.set(bi); emit("set", t); }
    { A t = a; t.clear(bi); emit("clear", t); }
    { A t = a; t.invert(bi); emit("invert", t); }
    { A t = a; t[bi] = a[(bi + 1) % W]; emit("[i]=[j]", t); }
    emit_b("a[ap]", a[ap_uint<11>(bi)]);
    { A t = a, u2 = ~a; t[bi] = u2[(bi + 1) % W]; emit("[i]=ref[j]", t); }
    { A t = a; t[ap_uint<11>(bi)] = true; emit("[ap]=1", t); }
    { A t = a; t[bi] |= 3; emit("[i]|=3", t); }
    { A t = a; t[bi] ^= ap_uint<2>(1); emit("[i]^=ap", t); }
    { A t = a; auto bb = t[bi]; bb += ap_uint<3>(3); emit("bitref+=", t); }
    // ranges
    int hi = r.below(W), lo = r.below(W);
    if (hi < lo) { int x = hi; hi = lo; lo = x; }
    { ap_uint<W> v = a.range(hi, lo); emit("range", v); }
    { ap_uint<W> v = a.range(lo, hi); emit("range_rev", v); }
    { ap_uint<W> v = a(hi, lo); emit("paren", v); }
    { ap_uint<W> v = a.range(ap_uint<11>(hi), ap_int<12>(lo)); emit("range(ap)", v); }
    { ap_uint<W> v = a.range(); emit("range()", v); }
    emit("-range", -a.range(hi, lo));
    emit("!range", !a.range(hi, lo));
    emit("range<<ks", a.range(hi, lo) << ks);
    emit("range>>ku", a.range(hi, lo) >> ku);
    { A t = a; auto rr = t.range(hi, lo); rr += ap_uint<5>(r.below(32)); emit("rangeref+=", t); }
    { A t = a; auto rr = t.range(hi, lo); rr <<= ap_uint<3>(r.below(8)); emit("rangeref<<=", t); }
    { A t = a; t.range(hi, lo) |= ap_uint<W>(rnd_ap<ap_uint<W> >(r)); emit("range|=", t); }
    { A t = a; t.range(hi, lo) ^= rnd_ap<A>(r); emit("range^=", t); }
    { A t = a; t.range(hi, lo) = rnd_ap<ap_int<W> >(r); emit("range=", t); }
    { A t = a; t.range(lo, hi) = rnd_ap<ap_uint<W> >(r); emit("range_rev=", t); }
    { A t = a; t.range(hi, lo) = i; emit("range=i", t); }
    { A t = a; t(hi, lo) = ll; emit("paren=ll", t); }
    { A t = a, u2 = ~a; t.range(hi, lo) = u2.range(lo, hi); emit("range=range", t); }
    emit("range+i", a.range(hi, lo) + i);
    emit("range*u", a.range(hi, lo) * u);
    emit("range<<3", a.range(hi, lo) << 3);
    emit("~range", ~a.range(hi, lo));
    emit_b("range==i", a.range(hi, lo) == i);
    emit_b("range<ll", a.range(hi, lo) < ll);
    emit_c("range.to_int", a.range(hi, lo).to_int());
    emit_c("range.len", a.range(hi, lo).length());
    emit_b("range.and_r", a.range(hi, lo).and_reduce());
    emit_b("range.or_r", a.range(hi, lo).or_reduce());
    emit_b("range.xor_r", a.range(hi, lo).xor_reduce());
    // reductions and other members
    emit_b("and_r", a.and_reduce()); emit_b("or_r", a.or_reduce()); emit_b("xor_r", a.xor_reduce());
    emit_b("nand_r", a.nand_reduce()); emit_b("nor_r", a.nor_reduce()); emit_b("xnor_r", a.xnor_reduce());
    emit_b("iszero", a.iszero()); emit_b("sign", a.sign());
    emit_c("clz", a.countLeadingZeros());
    { A t = a; t.lrotate(r.below(W)); emit("lrotate", t); }
    { A t = a; t.rrotate(r.below(W)); emit("rrotate", t); }
    { A t = a; t.reverse(); emit("reverse", t); }
    { A t = a; t.b_not(); emit("b_not", t); }
    emit_s("str2", a.to_string(2)); emit_s("str8", a.to_string(8));
    emit_s("str10", a.to_string(10)); emit_s("str16", a.to_string(16));
    emit_s("str16u", a.to_string(16, false));
    // concatenation with C integers
    emit("(a,i)", (a, i)); emit("(ll,a)", (ll, a)); emit("(a,true)", (a, true));
    emit("(range,i)", (a.range(hi, lo), i)); emit("(i,range)", (i, a.range(hi, lo)));
    { A am = a; emit("(a[i],u)", (am[bi], u)); emit("(u,a[i])", (u, am[bi])); }
  }
}

// ── operations between two types ───────────────────────────────────────────────────────

template <int W1, bool S1, int W2, bool S2> void run_pair(Rng& r, int iters) {
  typedef typename T_<W1, S1>::type A;
  typedef typename T_<W2, S2>::type B;
  for (int it = 0; it < iters; ++it) {
    std::snprintf(g_ctx, sizeof g_ctx, "%c%d_%c%d#%d", S1 ? 's' : 'u', W1, S2 ? 's' : 'u', W2, it);
    const A a = rnd_ap<A>(r);
    const B b = rnd_ap<B>(r);
    const B bnz = nz_ap<B>(r);
    emit("a", a); emit("b", b); emit("bnz", bnz);
    emit("a+b", a + b); emit("a-b", a - b); emit("a*b", a * b);
    emit_div("a/b", a / bnz, a, bnz, false); emit_div("a%b", a % bnz, a, bnz, true);
    emit("a&b", a & b); emit("a|b", a | b); emit("a^b", a ^ b);
    emit("b-a", b - a);
    if (!all_zero(a)) { emit_div("b/a", b / a, b, a, false); emit_div("b%a", b % a, b, a, true); }
    emit_b("a==b", a == b); emit_b("a!=b", a != b); emit_b("a<b", a < b);
    emit_b("a<=b", a <= b); emit_b("a>b", a > b); emit_b("a>=b", a >= b);
    { A t = a; t += b; emit("+=", t); }
    { A t = a; t -= b; emit("-=", t); }
    { A t = a; t *= b; emit("*=", t); }
    { A t = a; t /= bnz; emit_div("/=", t, a, bnz, false); }
    { A t = a; t %= bnz; emit_div("%=", t, a, bnz, true); }
    { A t = a; t &= b; emit("&=", t); }
    { A t = a; t |= b; emit("|=", t); }
    { A t = a; t ^= b; emit("^=", t); }
    { A t = a; t <<= b; emit("<<=", t); }
    { A t = a; t >>= b; emit(">>=", t); }
    emit("a<<b", a << b); emit("a>>b", a >> b);
    { B c = a; emit("B(a)", c); }
    { A t = a; t = b; emit("a=b", t); }
    // bit and range selects as operands (bit selects of non-const values are references)
    A am = a;
    B bm = b;
    int bi = r.below(W2);
    emit("a+b[i]", a + bm[bi]);
    emit("b[i]&a", bm[bi] & a);
    emit_b("b[i]==a", bm[bi] == a);
    emit("a<<b[i]", a << bm[bi]);
    { A t = a; t += bm[bi]; emit("+=b[i]", t); }
    { A t = a; t[r.below(W1)] = b; emit("[i]=b", t); }
    int hi = r.below(W2), lo = r.below(W2);
    if (hi < lo) { int x = hi; hi = lo; lo = x; }
    emit("a+range", a + b.range(hi, lo));
    emit("range-a", b.range(hi, lo) - a);
    emit("a^range", a ^ b.range(hi, lo));
    emit_b("range<a", b.range(hi, lo) < a);
    emit_b("a==range", a == b.range(hi, lo));
    emit("a>>range", a >> b.range(hi, lo));
    { A t = a; t -= b.range(hi, lo); emit("-=range", t); }
    { A t = a; int h1 = r.below(W1), l1 = r.below(W1); t.range(h1 > l1 ? h1 : l1, h1 > l1 ? l1 : h1) = b; emit("range=b", t); }
    emit("rr+rr", a.range(W1 - 1, 0) + b.range(hi, lo));
    // concatenation
    { ap_uint<W1 + W2> c = (a, b); emit("(a,b)", c); }
    { ap_uint<W1 + W2> c = a.concat(b); emit("a.concat(b)", c); }
    { ap_uint<W1 + W2 + W1> c = (a, b, a); emit("(a,b,a)", c); }
    { ap_uint<W1 + W2> c = (a.range(W1 - 1, 0), b.range(hi, lo)); emit("(ra,rb)", c); }
    { ap_uint<1 + W2> c = (am[0], bm); emit("(a[0],b)", c); }  // (bit, const ap) dangles in Vitis
    { ap_uint<W1 + 1> c = (a, bm[bi]); emit("(a,b[i])", c); }
    {
      A x = a;
      B y = b;
      ap_uint<W1 + W2> v = rnd_ap<ap_uint<W1 + W2> >(r);
      (x, y) = v;
      emit("cat=x", x); emit("cat=y", y);
      (x.range(W1 - 1, 0), y[bi]) = rnd_ap<ap_int<W1 + 1> >(r);
      emit("cat2=x", x); emit("cat2=y", y);
    }
    emit("cat<<3", (a, b) << 3);
    emit("cat>>i", (a, b) >> r.below(W1 + W2 + 2));
    emit("cat+cat", (a, b) + (b, a));
    emit("a&cat", am & (a, b));
    emit_b("cat==a", (a, b) == a);
    emit_b("cat<i", (a, b) < rnd_i(r));
    emit("(cat,i)", ((a, b), rnd_i(r)));
    emit("(i,cat)", (rnd_i(r), (a, b)));
  }
}

// Job k belongs to part ((k / NPARTS) even ? k % NPARTS : NPARTS - 1 - k % NPARTS), jobs
// listed from the most expensive to compile; PART < 0 builds them all.
#ifndef PART
#define PART -1
#endif
#ifndef NPARTS
#define NPARTS 1
#endif
#define JOB_PART(k) (((k) / NPARTS) % 2 == 0 ? (k) % NPARTS : NPARTS - 1 - (k) % NPARTS)
#define IN_JOB(k) (PART < 0 || JOB_PART(k) == PART)
#define S1(W) run_single<W, true>(r, 6); run_single<W, false>(r, 6);
// every signedness combination on the pairs around the word boundaries, two or one on the rest
#define P4(A, B) run_pair<A, true, B, true>(r, 4); run_pair<A, true, B, false>(r, 4); \
                 run_pair<A, false, B, true>(r, 4); run_pair<A, false, B, false>(r, 4);
#define P2(A, B) run_pair<A, true, B, false>(r, 4); run_pair<A, false, B, true>(r, 4);
#define P1S(A, B) run_pair<A, true, B, true>(r, 4);
#define P1U(A, B) run_pair<A, false, B, false>(r, 4);

int main() {
  Rng r{0x5EEDF00Dull};
#if IN_JOB(0)
  S1(1024)
#endif
#if IN_JOB(1)
  S1(512)
#endif
#if IN_JOB(2)
  S1(257)
#endif
#if IN_JOB(3)
  S1(256)
#endif
#if IN_JOB(4)
  S1(200)
#endif
#if IN_JOB(5)
  S1(128)
#endif
#if IN_JOB(6)
  S1(100)
#endif
#if IN_JOB(7)
  S1(65)
#endif
#if IN_JOB(8)
  P4(64, 65)
#endif
#if IN_JOB(9)
  P4(65, 64)
#endif
#if IN_JOB(10)
  P4(100, 33)
#endif
#if IN_JOB(11)
  P4(33, 100)
#endif
#if IN_JOB(12)
  P4(1, 1)
#endif
#if IN_JOB(13)
  P4(8, 8)
#endif
#if IN_JOB(14)
  P4(13, 17)
#endif
#if IN_JOB(15)
  P4(31, 33)
#endif
#if IN_JOB(16)
  P4(32, 32)
#endif
#if IN_JOB(17)
  P4(32, 16)
#endif
#if IN_JOB(18)
  P4(16, 32)
#endif
#if IN_JOB(19)
  P4(63, 64)
#endif
#if IN_JOB(20)
  P4(64, 64)
#endif
#if IN_JOB(21)
  P4(64, 1)
#endif
#if IN_JOB(22)
  P2(65, 65)
#endif
#if IN_JOB(23)
  P2(128, 64)
#endif
#if IN_JOB(24)
  P2(64, 128)
#endif
#if IN_JOB(25)
  P2(200, 100)
#endif
#if IN_JOB(26)
  P2(100, 200)
#endif
#if IN_JOB(27)
  P2(256, 257)
#endif
#if IN_JOB(28)
  P2(257, 256)
#endif
#if IN_JOB(29)
  P2(512, 31)
#endif
#if IN_JOB(30)
  P2(1024, 8)
#endif
#if IN_JOB(31)
  P2(8, 1024)
#endif
#if IN_JOB(32)
  P2(1, 200)
#endif
#if IN_JOB(33)
  S1(1)
#endif
#if IN_JOB(34)
  S1(3)
#endif
#if IN_JOB(35)
  S1(7)
#endif
#if IN_JOB(36)
  S1(8)
#endif
#if IN_JOB(37)
  S1(13)
#endif
#if IN_JOB(38)
  S1(16)
#endif
#if IN_JOB(39)
  S1(17)
#endif
#if IN_JOB(40)
  S1(31)
#endif
#if IN_JOB(41)
  S1(32)
#endif
#if IN_JOB(42)
  S1(33)
#endif
#if IN_JOB(43)
  S1(63)
#endif
#if IN_JOB(44)
  S1(64)
#endif
#if IN_JOB(45)
  P2(3, 7)
#endif
#if IN_JOB(46)
  P2(7, 3)
#endif
#if IN_JOB(47)
  P2(16, 17)
#endif
#if IN_JOB(48)
  P2(17, 13)
#endif
#if IN_JOB(49)
  P2(31, 32)
#endif
#if IN_JOB(50)
  P2(63, 63)
#endif
#if IN_JOB(51)
  P1S(128, 128)
#endif
#if IN_JOB(52)
  P1U(200, 200)
#endif
#if IN_JOB(53)
  P1S(512, 512)
#endif
#if IN_JOB(54)
  P1U(1024, 1024)
#endif
#if IN_JOB(55)
  P1S(1024, 1024)
#endif
#if IN_JOB(56)
  P1U(257, 1)
#endif
#if IN_JOB(57)
  P1S(3, 512)
#endif
#if IN_JOB(58)
  P1U(13, 65)
#endif
  std::printf("lines %llu\n", g_lines);
  return 0;
}
