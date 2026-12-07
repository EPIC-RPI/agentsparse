// Hand-checked behaviour of hls_compat_apint.h (plain g++, no vendor header): wrapping at
// non-power-of-two widths, result widths, wide multiply and shift, bit and range
// assignment, concatenation, and the C-style uses a portable HLS core makes of ap types.
#include "hls_compat_apint.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

static int failures = 0, checks = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    ++checks;                                                          \
    if (!(cond)) {                                                     \
      ++failures;                                                      \
      std::printf("FAIL line %d: %s\n", __LINE__, #cond);              \
    }                                                                  \
  } while (0)

typedef ap_uint<17> mag_t;
typedef uint32_t count_t;

static mag_t magnitude(int32_t wide) { return (mag_t)(wide < 0 ? -wide : wide); }

int main() {
  // non-power-of-two wrap
  ap_uint<17> m = 0x1FFFF;
  m = m + 1;
  CHECK(m == 0);
  m = 0x1FFFF;
  m += 1;
  CHECK(m == 0);
  m = 0;
  --m;
  CHECK(m.to_uint() == 0x1FFFFu);
  ap_int<13> s = 4095;
  s = s + 1;
  CHECK(s == -4096);
  s = -4096;
  s = s - 1;
  CHECK(s == 4095);
  s = 4095;
  s++;
  CHECK(s.to_int() == -4096);

  // result widths
  ap_uint<8> a8 = 255, b8 = 1;
  static_assert(decltype(a8 + b8)::width == 9, "u8 + u8 is 9 bits");
  static_assert(decltype(a8 * b8)::width == 16, "u8 * u8 is 16 bits");
  static_assert(decltype(a8 - b8)::width == 9 && decltype(a8 - b8)::sign_flag, "u8 - u8 is s9");
  static_assert(decltype(a8 + 1)::width == 33, "u8 + int is 33 bits");
  static_assert(decltype(-a8)::width == 9, "-u8 is s9");
  static_assert(decltype(a8 << 3)::width == 8, "shift keeps the left type");
  ap_uint<9> sum = a8 + b8;
  CHECK(sum == 256);
  ap_uint<8> trunc = a8 + b8;
  CHECK(trunc == 0);

  // 200-bit multiply and shift
  ap_uint<100> p = ap_uint<100>(1) << 99;
  ap_uint<200> sq = p * p;
  CHECK(sq == (ap_uint<200>(1) << 198));
  CHECK(sq[198] && !sq[197] && !sq[199]);
  CHECK((sq >> 198) == 1);
  ap_uint<100> x = (ap_uint<100>(1) << 64) + 3, y = (ap_uint<100>(1) << 64) + 5;
  ap_uint<200> xy = x * y;  // 2^128 + 8 * 2^64 + 15
  CHECK(xy.range(63, 0) == 15);
  CHECK(xy.range(127, 64) == 8);
  CHECK(xy.range(199, 128) == 1);
  ap_int<200> neg = -ap_int<200>(xy);
  CHECK(neg < 0 && -neg == xy);
  ap_uint<1024> big = 1;
  big <<= 1000;
  CHECK(big[1000] && big.countLeadingZeros() == 23);
  CHECK(((big - 1) >> 999) == 1);

  // bit and range assignment
  ap_uint<16> v = 0;
  v.range(11, 4) = 0xAB;
  CHECK(v == 0x0AB0);
  v[0] = 1;
  CHECK(v == 0x0AB1);
  v(15, 12) = 0xF;
  CHECK(v == 0xFAB1);
  ap_uint<8> rev = ap_uint<8>(0x01).range(0, 7);  // hi < lo reads the bits reversed
  CHECK(rev == 0x80);
  CHECK(v.range(7, 4).to_uint() == 0xBu);
  ap_int<8> sr = 0;
  sr.range(7, 4) = 9;  // the sign bit is part of the range
  CHECK(sr == -112);

  // concatenation
  ap_uint<4> h = 0xA;
  ap_uint<8> l = 0x5C;
  ap_uint<12> c = (h, l);
  CHECK(c == 0xA5C);
  (h, l) = ap_uint<12>(0x123);
  CHECK(h == 1 && l == 0x23);
  ap_uint<20> c3 = (h, l, h);
  CHECK(c3 == 0x1231);

  // C-style uses of a portable core
  CHECK(magnitude(-70000) == 70000);
  CHECK(magnitude(200000) == 200000 - 131072);
  mag_t thr = 1000;
  int hits = 0;
  ap_uint<32> kept = 0;
  for (int k = 0; k < 10; ++k) {
    mag_t mk = magnitude(k * 300 - 1500);
    kept += mk >= thr ? 1 : 0;
    if (mk >= thr) ++hits;
  }
  CHECK(hits == 3 && kept == 3);
  count_t n = (count_t)kept;
  CHECK(n == 3u);
  char buf[32];
  std::snprintf(buf, sizeof buf, "%u", (unsigned)magnitude(-12345));
  CHECK(std::string(buf) == "12345");
  int arr[4] = {10, 20, 30, 40};
  ap_uint<2> idx = 3;
  CHECK(arr[idx] == 40);
  std::vector<ap_uint<8> > vec(3);
  CHECK(vec[0] == 0 && vec[2] == 0);
  vec.push_back(ap_uint<8>(300));
  CHECK(vec[3] == 44);
  ap_uint<8> d;  // zero here (Vitis C simulation leaves it indeterminate)
  CHECK(d == 0);
  ap_int<70> big1 = -5;
  ap_int<70> copy = big1;
  CHECK(copy == -5 && copy.to_int64() == -5);
  static_assert(std::is_trivially_copyable<ap_uint<100> >::value, "trivially copyable");
  static_assert(std::is_same<ap_int<8>::RetType, long long>::value, "ap_int converts to long long");
  static_assert(std::is_same<ap_uint<100>::RetType, unsigned long long>::value,
                "ap_uint converts to unsigned long long");
  long long implicit = ap_int<8>(-3);
  CHECK(implicit == -3);
  unsigned long long low = (ap_uint<100>(1) << 64) + 7;  // the low 64 bits
  CHECK(low == 7);

  // shifts and comparisons as Vitis defines them
  CHECK((ap_uint<8>(0x81) << -1) == 0x40);  // a negative amount shifts the other way
  CHECK((ap_uint<8>(0x81) << 8) == 0);
  CHECK((ap_int<8>(-3) >> 9) == -1);
  CHECK(!(ap_int<8>(-1) < ap_uint<32>(0)));  // C-like: the unsigned side is 32 bits wide
  CHECK(ap_int<8>(-1) < ap_uint<8>(0));      // both narrower than 32: by value
  CHECK(ap_uint<16>(40000) / ap_int<8>(-2) == 0);  // Vitis divides these unsigned
  CHECK(ap_int<64>(3e7) == -3554432);              // Vitis' double conversion

  std::printf("%s %d checks, %d failures\n", failures ? "FAIL" : "PASS", checks, failures);
  return failures ? 1 : 0;
}
