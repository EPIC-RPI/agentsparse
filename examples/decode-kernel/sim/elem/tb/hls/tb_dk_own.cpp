// Testbench runner of the own float functions (dk_fp.h, dk_own.h) on the golden vectors of
// the case "own": every stage against the vendored emulator function it names, including
// its non-finite flag (status 3). C only: these are not top functions.
#include "dk_own.h"
#include "dk_tb.h"

typedef std::vector<uint32_t> u32v;

static u32v arr(const std::string &dir, const char *name, long long n) {
  return hls_tb::load<uint32_t>(dir, name, (size_t)n, (size_t)n);
}

static int report(const char *what, long long i, uint32_t a, uint32_t b, uint32_t got,
                  uint32_t want, int &bad) {
  if (bad++ < 8)
    fprintf(stderr, "  %s[%lld] in %08x %08x: got %08x want %08x\n", what, i, a, b, got, want);
  return 1;
}

// a two-operand stage: `fn(a, b)` against <name>_ref; where <name>_bad is 1 (the
// emulator raises: status 3) the result must be non-finite instead (f_nf)
template <typename F>
static int binary(const std::string &dir, const std::string &name, F fn) {
  const long long n = hls_tb::meta(dir, (name + "_n").c_str());
  const u32v a = arr(dir, (name + "_a").c_str(), n), b = arr(dir, (name + "_b").c_str(), n);
  const u32v ref = arr(dir, (name + "_ref").c_str(), n);
  const u32v flag = arr(dir, (name + "_bad").c_str(), n);
  int bad = 0;
  for (long long i = 0; i < n; i++) {
    const fb_t g = fn((fb_t)a[i], (fb_t)b[i]);
    const uint32_t got = g.to_uint();
    if (flag[i] ? !f_nf(g) : got != ref[i])
      report(name.c_str(), i, a[i], b[i], got, ref[i], bad);
  }
  return bad;
}

static fb_t do_recip(fb_t a, fb_t) { return recip_own(a); }
static fb_t do_rsqrt(fb_t a, fb_t) { return rsqrt_own(a); }
static fb_t do_ldexp(fb_t a, fb_t b) { return ldexp_own(a, (HLS_INT(8))b); }
static fb_t do_sig(fb_t a, fb_t) { return sig_eval(a); }
static fb_t do_key(fb_t a, fb_t) { return f_key(a); }
static fb_t do_i2f(fb_t a, fb_t b) {  // a: low 32 bits, b: high 32 bits
  return i2f_own((HLS_INT(64))(((HLS_UINT(64))b << 32) | (HLS_UINT(64))a));
}
static fb_t do_rne(fb_t a, fb_t) { return (fb_t)(HLS_UINT(32))(HLS_INT(32))rne_own(a); }
static fb_t do_split(fb_t a, fb_t b) {  // b: 0 the index, 1 the fraction
  HLS_UINT(10) i;
  fb_t t;
  sig_split(a, i, t);
  return b == 0 ? (fb_t)i : t;
}

int run_dk_own(const std::string &dir) {
  return binary(dir, "fmul", fmul_own) + binary(dir, "fmulz", fmul_z) +
         binary(dir, "fadd", fadd_z) + binary(dir, "fsub", fsub_z) +
         binary(dir, "fadd", fadd_reg) +  // the registered adder: the same bits (d_rope)
         binary(dir, "recip", do_recip) + binary(dir, "rsqrt", do_rsqrt) +
         binary(dir, "ldexp", do_ldexp) + binary(dir, "sig", do_sig) +
         binary(dir, "key", do_key) + binary(dir, "i2f", do_i2f) + binary(dir, "rne", do_rne) +
         binary(dir, "split", do_split);
}
