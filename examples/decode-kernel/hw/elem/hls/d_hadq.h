// d_hadq / d_hadqf: d_had (the online Walsh-Hadamard transform between d_swiglu's S7 mq
// and the down projection's quantiser) in fixed point. The same single streaming pass as
// d_had (d_had.h: chunks of HQ_LC = W_E / HQ_SHARE lanes, in-chunk butterflies, a streaming
// stage a wider step, the kernel's stage order), on HQ_W-bit two's-complement integers:
// each input lane is converted once (hq_fix: x * 2^F, F static from the command or the
// frame's largest exponent), the butterflies are exact integer add/subtracts (a stage
// whose bit is set in HQ_SHIFT floors its results by one bit), and the output is either
// d_quant's site-3 frames directly (d_hadq: the normalisation and the quantiser's scale
// are one multiply-round-clamp a lane, hq_qcodes) or d_had's float S38 stream (d_hadqf:
// int -> float and the normalisation multiply a lane, hq_fout). Golden: model/dk_hadq.py.
#ifndef D_HADQ_H
#define D_HADQ_H
#include "d_quant.h"
#include "had_table.h"

#define UNIT_HADQ UNIT_QUANT  // d_hadq takes d_quant's place in the graph
#define UNIT_HADQF 24  // provisional: as a drop-in for d_had it would take d_had's 20
#define OP_HADQ 1
#define HQ_SITE 3                      // down_in: the site of the S8 header and S9 word
#define HQ_LC (W_E / HQ_SHARE)         // lanes a chunk
#define HQ_NCMAX (HAD_NMAX / HQ_LC)    // chunks of the longest vector
#define HQ_ROWS (HAD_NMAX / W_E)       // words of the longest vector
#define HQ_MW (HQ_MQ + 9)              // bits of the quantiser's reciprocal M

#if W_E != 16 || HAD_NMAX != 8192
#error "d_hadq is built for W_E = 16 and HAD_NMAX = 8192 (its stage list is written out)"
#endif
#if HQ_SHARE != 1 && HQ_SHARE != 2 && HQ_SHARE != 4
#error "HQ_SHARE is 1, 2 or 4"
#endif
#if HQ_W < 8 || HQ_W > 32 || HQ_MQ < 1 || HQ_MQ > 16
#error "HQ_W is 8 to 32 and HQ_MQ 1 to 16"
#endif

// Bits of the values after stage s (step 2^s elements); s = -1: the converted input.
// (No recursion: Vitis HLS refuses recursive functions, constexpr ones included.)
static constexpr int32_t hq_ws(int32_t s) {
  return s < 0 ? HQ_W
               : HQ_W + s + 1 - __builtin_popcount((uint32_t)HQ_SHIFT & ((2u << s) - 1u));
}
static constexpr int32_t hq_lg(int32_t v) { return v <= 1 ? 0 : 31 - __builtin_clz((uint32_t)v); }
static constexpr int32_t hq_max(int32_t a, int32_t b) { return a > b ? a : b; }
#define HQ_WY hq_ws(HAD_LOG_N - 1)  // bits of the transform's output
#define HQ_WR (HQ_WY + 1)           // bits of the output range R = hi - lo

template <int WD>
using hq_c = HLS_UINT(WD * HQ_LC);  // a chunk: HQ_LC lanes of WD bits
typedef HLS_UINT(16) hw_t;          // a chunk's index
typedef HLS_UINT(16) hfl_t;         // the frame's verdict: [0] good, [1] non-finite input,
                                    // [2] saturated, [15:4] F (signed)
typedef HLS_INT(12) hf_t;           // a scale exponent F or Fq
#define HQ_CH(T, s) hls::stream<T> s; DK_FIFO4(s);

// Stage:      hq_ok
// Function:   Whether the task accepts a command: HADQ with n (arg1) a power of two in
//             [nmin, HAD_NMAX]; any other is refused (status 7).
// Golden:     model/dk_hadq.py::hadq_task
// Latency:    combinational
// Interfaces: command [level]: c, nmin;
//             accepted [level]: return
// Parameters: HAD_NMAX
static inline bool hq_ok(const cmd_s &c, len_t nmin) {
  const len_t n = c.arg1;
  return c.opcode == OP_HADQ && n >= nmin && n <= HAD_NMAX && (n & (n - 1)) == 0;
}

// Stage:      hq_fix
// Function:   One binary32 lane to HQ_W-bit two's complement: q = sat(rha(x 2^f)), x =
//             (2^23 + m) 2^(e - 150) (e = 0: 0); k = e - 150 + f: k >= 0 shifts the
//             significand left (beyond HQ_W - 24 it saturates), k < 0 right by r = -k
//             rounding half away from zero, (sig + 2^(r-1)) >> r (0 from r = 26 on); sat
//             when q is outside the HQ_W-bit range (q is then clamped).
// Golden:     model/dk_hadq.py::to_fixed
// Latency:    combinational (a barrel shifter and an incrementer)
// Interfaces: lane [level]: u, f;
//             saturated [level]: sat;
//             value [level]: return
// Parameters: HQ_W
static inline HLS_INT(HQ_W) hq_fix(fb_t u, hf_t f, bool &sat) {
  const HLS_UINT(8) e = u(30, 23);
  const HLS_UINT(25) sig = e == 0 ? (HLS_UINT(25))0 : (HLS_UINT(25))(u(22, 0) | (1u << 23));
  const HLS_INT(13) k = (HLS_INT(13))e - 150 + f;
  const bool big = sig != 0 && k > (HQ_W - 24);
  const HLS_UINT(6) r = k >= 0 ? (HLS_UINT(6))0 : k < -26 ? (HLS_UINT(6))26 : (HLS_UINT(6))(-k);
  HLS_UINT(HQ_W + 1) mag;
  if (k >= 0)
    mag = (HLS_UINT(HQ_W + 1))sig << (HLS_UINT(4))(big ? 0 : (int32_t)k);
  else
    mag = (HLS_UINT(HQ_W + 1))((HLS_UINT(26))(sig + ((HLS_UINT(26))1 << (r - 1))) >> r);
  const bool neg = u[31] == 1;
  const HLS_UINT(HQ_W + 1) lim = ((HLS_UINT(HQ_W + 1))1 << (HQ_W - 1)) - (neg ? 0 : 1);
  sat = big || mag > lim;
  const HLS_UINT(HQ_W + 1) m = sat ? lim : mag;
  return neg ? (HLS_INT(HQ_W))(-(HLS_INT(HQ_W + 2))m) : (HLS_INT(HQ_W))m;
}

// Stage:      hq_lane
// Function:   Lane l of a chunk of WD-bit lanes, as a signed value.
// Golden:     model/dk_hadq.py::butterflies
// Latency:    combinational (l is a constant in every unrolled caller)
// Interfaces: chunk [level]: x, l;
//             lane [level]: return
// Parameters: HQ_SHARE
template <int WD>
static inline HLS_INT(WD) hq_lane(const hq_c<WD> &x, int32_t l) {
  return (HLS_INT(WD))x(WD * l + WD - 1, WD * l);
}

// Stage:      hq_lanes
// Function:   One add/subtract a lane on two chunks of WI-bit lanes: a + b, or a - b with
//             sub (b inverted and a carry in: one adder), floored by WI + 1 - WO bits (0 or
//             1: the stage's HQ_SHIFT bit); with pass, a sign-extended (a stage the
//             command's length does not reach). DEFECT 7 (planted) wraps the result to
//             31 bits.
// Golden:     model/dk_hadq.py::butterflies
// Latency:    an adder (combinational)
// Interfaces: chunks [level]: a, b;
//             controls [level]: sub, pass;
//             result [level]: return
// Parameters: HQ_SHARE, HQ_SHIFT, DEFECT
template <int WI, int WO>
static inline hq_c<WO> hq_lanes(const hq_c<WI> &a, const hq_c<WI> &b, bool sub, bool pass) {
  hq_c<WO> y = 0;
  for (int l = 0; l < HQ_LC; l++) {
    HLS_UNROLL();
    const HLS_INT(WI + 1) al = hq_lane<WI>(a, l);
    const HLS_INT(WI + 1) bl = hq_lane<WI>(b, l);
    const HLS_INT(WI + 1) bx = sub ? (HLS_INT(WI + 1))~bl : bl;
    const HLS_INT(WI + 1) r = (HLS_INT(WI + 1))(al + bx + (HLS_UINT(1))sub);
    HLS_INT(WO) o = pass ? (HLS_INT(WO))al : (HLS_INT(WO))(r >> (WI + 1 - WO));
#if DEFECT == 7  // planted: a streaming stage's result wrapped to 31 bits (a width too narrow)
    o = (HLS_INT(WO))(HLS_INT(31))o;
#endif
    y(WO * l + WO - 1, WO * l) = (HLS_UINT(WO))o;
  }
  return y;
}

// Stage:      hq_inc
// Function:   The stages inside a chunk, step 1, 2, ... HQ_LC / 2 lanes in that order: lane
//             q with bit S clear becomes x[q] + x[q + S], lane q + S becomes x[q] - x[q +
//             S], each floored by one bit where HQ_SHIFT says (values held at the widest
//             in-chunk width, HQ_W + HQ_LOG_C bits).
// Golden:     model/dk_hadq.py::butterflies
// Latency:    HQ_LOG_C adder depths (combinational)
// Interfaces: chunk [level]: x;
//             result [level]: return
// Parameters: HQ_SHARE, HQ_LOG_C, HQ_SHIFT
static hq_c<hq_ws(HQ_LOG_C - 1)> hq_inc(const hq_c<HQ_W> &x) {
  typedef HLS_INT(HQ_W + HQ_LOG_C) iv_t;
  iv_t v[HQ_LC], w[HQ_LC];
  for (int l = 0; l < HQ_LC; l++) {
    HLS_UNROLL();
    v[l] = hq_lane<HQ_W>(x, l);
  }
  for (int g = 0; g < HQ_LOG_C; g++) {
    HLS_UNROLL();
    const int32_t S = 1 << g;
    for (int q = 0; q < HQ_LC; q++) {
      HLS_UNROLL();
      const iv_t r = (q & S) ? (iv_t)(v[q & ~S] - v[q]) : (iv_t)(v[q] + v[q | S]);
      w[q] = ((HQ_SHIFT >> g) & 1) ? (iv_t)(r >> 1) : r;
    }
    for (int q = 0; q < HQ_LC; q++) {
      HLS_UNROLL();
      v[q] = w[q];
    }
  }
  const int32_t WO = hq_ws(HQ_LOG_C - 1);
  hq_c<WO> y = 0;
  for (int l = 0; l < HQ_LC; l++) {
    HLS_UNROLL();
    y(WO * l + WO - 1, WO * l) = (HLS_UINT(WO))(HLS_INT(WO))v[l];
  }
  return y;
}

// Stage:      hq_chunkp
// Function:   hq_inc on every chunk of the stream, nc chunks.
// Golden:     model/dk_hadq.py::butterflies
// Latency:    nc cycles plus HQ_LOG_C adder depths
// Loops:      hq_ww: II=1
// Interfaces: chunks in [stream]: in;
//             chunks out [stream]: out;
//             count [static]: nc
// Parameters: HQ_SHARE
template <typename IN, typename OUT>
static void hq_chunkp(IN &in, OUT &out, hw_t nc) {
hq_ww:
  for (hw_t t = 0; t < nc; t++) {
    DK_PIPELINE();
    out.write(hq_inc(in.read()));
  }
}

// Stage:      hq_x1
// Function:   The streaming stage of step 1 chunk (stage HQ_LOG_C): chunks 2j, 2j + 1 (a,
//             b) out as a + b at chunk 2j + 1's arrival and a - b one chunk later.
// Golden:     model/dk_hadq.py::butterflies
// Latency:    1 chunk, plus an adder
// Loops:      hq_x1t: II=1
// Interfaces: chunks in [stream]: in;
//             chunks out [stream]: out;
//             count [static]: nc
// Parameters: HQ_SHARE, HQ_SHIFT
template <typename IN, typename OUT>
static void hq_x1(IN &in, OUT &out, hw_t nc) {
  const int32_t WI = hq_ws(HQ_LOG_C - 1), WO = hq_ws(HQ_LOG_C);
  hq_c<WI> a = 0, b = 0;
hq_x1t:
  for (hw_t t = 0; t < nc + 1; t++) {
    DK_PIPELINE();
    const hq_c<WI> x = t < nc ? in.read() : (hq_c<WI>)0;
    const bool second = (t & 1) != 0;
    const hq_c<WO> y = hq_lanes<WI, WO>(a, second ? x : b, !second, false);
    if (second) b = x;
    else a = x;
    if (t >= 1) out.write(y);
  }
}

// Stage:      hq_sdf
// Function:   The streaming stage of step S chunks, 2 <= S (stage HQ_LOG_C + log2 S), as
//             d_had's had_sdf: in each block of 2S chunks the first half (a) waits in A
//             while the stage puts out the previous block's differences A - B; the second
//             half (b) goes to B while it puts out the sums A + b. One adder a lane; A and
//             B hold S chunks of the stage's input width. A stage whose step is not below
//             half the vector (2 S > nc) passes its chunks on, sign-extended.
// Golden:     model/dk_hadq.py::butterflies
// Latency:    S chunks, plus an adder
// Loops:      hq_sdf_t: II=1
// Interfaces: chunks in [stream]: in;
//             chunks out [stream]: out;
//             count [static]: nc
// Parameters: HQ_SHARE, HQ_SHIFT
template <int S, typename IN, typename OUT>
static void hq_sdf(IN &in, OUT &out, hw_t nc) {
  const int32_t WI = hq_ws(HQ_LOG_C + hq_lg(S) - 1), WO = hq_ws(HQ_LOG_C + hq_lg(S));
  static hq_c<WI> A[S], B[S];
  const bool on = (hw_t)(2 * S) <= nc;
hq_sdf_t:
  for (hw_t t = 0; t < (on ? (hw_t)(nc + S) : nc); t++) {
    DK_PIPELINE();
    DK_DEP2(A);
    DK_DEP2(B);
    const hq_c<WI> x = t < nc ? in.read() : (hq_c<WI>)0;
    const hw_t addr = t & (hw_t)(S - 1);
    const bool second = (t & (hw_t)S) != 0;
    const hq_c<WI> a = A[addr];
    hq_c<WI> b;
    if (!on) {
      b = x;
    } else if (second) {
      b = x;
      B[addr] = x;
    } else {
      b = B[addr];
      if (t < nc) A[addr] = x;
    }
    const hq_c<WO> y = hq_lanes<WI, WO>(on ? a : x, b, !second, !on);
    if (!on || t >= (hw_t)S) out.write(y);
  }
}
#endif
