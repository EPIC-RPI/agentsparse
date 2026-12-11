// d_had: the online Walsh-Hadamard transform of the down projection's input, between
// d_swiglu (S7 mq) and d_quant's site 3 (S38 mh) (kernel contract 6.1 had, A2), as one
// streaming pass. The frame goes through once in chunks of HAD_LC = W_E / HAD_SHARE lanes,
// a chunk a cycle: the stages with a step below a chunk are butterflies inside the chunk;
// each wider stage (steps of 1, 2, 4, ... chunks) is a streaming butterfly that holds a
// block's first half in a delay memory until its second half arrives; then the
// normalisation multiply. Every butterfly is (a + b, a - b), in the kernel's stage order,
// step 1 first, whatever HAD_SHARE: the setting changes how many lanes share an adder
// (13 HAD_LC adders in all: 208, 104, 52, 26, 13 at HAD_SHARE 1, 2, 4, 8, 16), never an
// operation or its order. The input arrives far slower than a word a cycle (d_swiglu's
// input is paced by the weight stream), so sharing only lengthens the tail after the last
// input word: (n / HAD_LC) cycles (the study's design log, the table).
#ifndef D_HAD_H
#define D_HAD_H
#include "dk_fp.h"
#include "had_table.h"

#define UNIT_HAD 20
#define OP_HAD 1
#define HAD_LC (W_E / HAD_SHARE)       // lanes a chunk: lanes that pass a stage in one cycle
#define HAD_CW (32 * HAD_LC)           // bits of a chunk
#define HCHUNKS (HAD_NMAX / HAD_LC)    // chunks of the longest vector (512 at HAD_SHARE 1)

typedef HLS_UINT(HAD_CW) hv_t;  // a chunk's lanes
// A channel between two stages: a FIFO of four chunks. At the default two, a FIFO whose
// read side lags its write side by a cycle (the LUTRAM FIFO of this study's flow) passed two
// chunks in three cycles (measured: 767 cycles for 512 back-to-back words).
#define HAD_CH(T, s) hls::stream<T> s; DK_FIFO4(s);
typedef HLS_UINT(16) hw_t;      // a chunk's index in the vector

#if W_E != 16 || HAD_NMAX != 8192
#error "d_had is built for W_E = 16 and HAD_NMAX = 8192 (its stage list is written out)"
#endif
#if HAD_SHARE == 1  // the stream after the widest stage (step HCHUNKS / 2 chunks)
#define HAD_SLAST s10
#elif HAD_SHARE == 2
#define HAD_SLAST s11
#elif HAD_SHARE == 4
#define HAD_SLAST s12
#elif HAD_SHARE == 8
#define HAD_SLAST s13
#else
#define HAD_SLAST s14
#endif
#if HAD_SHARE != 1 && HAD_SHARE != 2 && HAD_SHARE != 4 && HAD_SHARE != 8 && HAD_SHARE != 16
#error "HAD_SHARE is 1, 2, 4, 8 or 16 (words' worth of lanes that share an adder)"
#endif

// Stage:      had_ok
// Function:   Whether d_had accepts a command: HAD with n (arg1) a power of two in
//             [2 W_E, HAD_NMAX]; any other is refused (status 7).
// Golden:     model/dk_elem.py::had_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: W_E, HAD_NMAX
static inline bool had_ok(const cmd_s &c) {
  const len_t n = c.arg1;
  return c.opcode == OP_HAD && n >= 2 * W_E && n <= HAD_NMAX && (n & (n - 1)) == 0;
}

// Stage:      had_inc
// Function:   The stages inside a chunk, step 1, 2, ... HAD_LC / 2 lanes in that order (the
//             reverse with DEFECT = 5: the same matrix, other roundings): lane q with bit
//             S clear becomes ftz(x[q] + x[q + S]), lane q + S becomes ftz(x[q] - x[q + S])
//             (the adder with the sign flipped: IEEE a - b). None at HAD_SHARE = 16.
// Golden:     model/dkv_had.py::had_order
// Latency:    HAD_LOG_C adder depths
// Interfaces: chunk [level]: x;
//             result [level]: return
// Parameters: W_E, HAD_SHARE, HAD_LOG_C, DEFECT
static hv_t had_inc(hv_t x) {
  fb_t v[HAD_LC], w[HAD_LC];
  for (int l = 0; l < HAD_LC; l++) {
    HLS_UNROLL();
    v[l] = x(32 * l + 31, 32 * l);
  }
  for (int g = 0; g < HAD_LOG_C; g++) {
    HLS_UNROLL();
    const uint8_t S = DEFECT == 5 ? (uint8_t)((HAD_LC / 2) >> g) : (uint8_t)(1 << g);
    for (int q = 0; q < HAD_LC; q++) {
      HLS_UNROLL();
      const bool hi = (q & S) != 0;
      w[q] = fadd_z(v[q & ~S], hi ? (fb_t)(v[q] ^ F_SIGN) : v[q | S]);
    }
    for (int q = 0; q < HAD_LC; q++) {
      HLS_UNROLL();
      v[q] = w[q];
    }
  }
  hv_t y = 0;
  for (int l = 0; l < HAD_LC; l++) {
    HLS_UNROLL();
    y(32 * l + 31, 32 * l) = v[l];
  }
  return y;
}

// Stage:      had_in
// Function:   The input side of one HAD: mq to its word with last, each of the count's nw
//             words on to the stages as HAD_SHARE chunks, low lanes first (zeros in place
//             of the words a frame that ends early does not have, so the stages always
//             see nw HAD_SHARE chunks); the frame's verdict to ok: false when last comes
//             early, is missing on word nw - 1 (the rest is then read and dropped) or sits
//             on the stub word.
// Golden:     model/dk_elem.py::had_task
// Latency:    nw HAD_SHARE cycles (longer when the words arrive slower)
// Loops:      had_iw: II=1
// Interfaces: mq [stream]: mq;
//             chunks [stream]: out;
//             verdict [stream]: ok;
//             count [static]: nw
// Parameters: W_E, HAD_SHARE
template <typename MQ, typename OUT, typename OK>
static void had_in(MQ &mq, OUT &out, OK &ok,
                   hw_t nw) {
  bool ended = false, good = true;
  HLS_UINT(VEC_W) held = 0;
had_iw:
  for (hw_t t = 0; t < (hw_t)(nw * HAD_SHARE); t++) {
    DK_PIPELINE();
    if ((t & (hw_t)(HAD_SHARE - 1)) == 0) {
      held = 0;
      if (!ended) {
        const vec_t w = mq.read();
        ended = vec_last(w);
        held = w(VEC_W - 1, 0);
        const bool fin = t == (hw_t)((nw - 1) * HAD_SHARE);
        if (ended != fin || (ended && vec_stub(w))) good = false;
      }
    }
    out.write((hv_t)held(HAD_CW - 1, 0));
#if HAD_SHARE > 1
    held = held >> HAD_CW;
#endif
  }
  ok.write(good);
  if (!ended) drain_vec(mq);  // the count's words came without last
}

// Stage:      had_chunkp
// Function:   had_inc on every chunk of the stream, nc chunks.
// Golden:     model/dkv_had.py::had_order
// Latency:    nc cycles plus HAD_LOG_C adder depths
// Loops:      had_ww: II=1
// Interfaces: chunks in [stream]: in;
//             chunks out [stream]: out;
//             count [static]: nc
// Parameters: W_E, HAD_SHARE
template <typename IN, typename OUT>
static void had_chunkp(IN &in, OUT &out, hw_t nc) {
had_ww:
  for (hw_t t = 0; t < nc; t++) {
    DK_PIPELINE();
    out.write(had_inc(in.read()));
  }
}

// Stage:      had_lanes
// Function:   One adder a lane: ftz(a + b), or ftz(a - b) with sub (the adder with b's
//             sign flipped: IEEE subtraction), lane by lane on two chunks.
// Golden:     model/dkv_had.py::had_order
// Latency:    an adder depth
// Interfaces: chunks [level]: a, b;
//             difference [level]: sub;
//             result [level]: return
// Parameters: W_E, HAD_SHARE
static inline hv_t had_lanes(hv_t a, hv_t b, bool sub) {
  hv_t y = 0;
  for (int l = 0; l < HAD_LC; l++) {
    HLS_UNROLL();
    const fb_t bl = b(32 * l + 31, 32 * l);
    y(32 * l + 31, 32 * l) = fadd_z((fb_t)a(32 * l + 31, 32 * l), sub ? (fb_t)(bl ^ F_SIGN) : bl);
  }
  return y;
}

// Stage:      had_x1
// Function:   The streaming stage of step 1 chunk: chunks 2j, 2j + 1 (a, b) out as a + b at
//             chunk 2j + 1's arrival and a - b one chunk later; a and b in registers.
// Golden:     model/dkv_had.py::had_order
// Latency:    1 chunk, plus an adder depth
// Loops:      had_x1t: II=1
// Interfaces: chunks in [stream]: in;
//             chunks out [stream]: out;
//             count [static]: nc
// Parameters: W_E, HAD_SHARE
template <typename IN, typename OUT>
static void had_x1(IN &in, OUT &out, hw_t nc) {
  hv_t a = 0, b = 0;
had_x1t:
  for (hw_t t = 0; t < nc + 1; t++) {
    DK_PIPELINE();
    const hv_t x = t < nc ? in.read() : (hv_t)0;
    const bool second = (t & 1) != 0;
    const hv_t y = had_lanes(a, second ? x : b, !second);
    if (second) b = x;
    else a = x;
    if (t >= 1) out.write(y);
  }
}

// Stage:      had_sdf
// Function:   The streaming stage of step S chunks, 2 <= S (a delay-feedback butterfly):
//             in each block of 2S chunks the first half (a) waits in A while the stage puts
//             out the previous block's differences ftz(A - B); the second half (b) goes
//             to B while it puts out the sums ftz(A + b). So the output is the stage's
//             transform in order, S chunks late; one adder a lane; A and B S chunks each,
//             one read and one write a cycle (a chunk written is read again S >= 2 trips
//             later: DK_DEP2). A stage whose step is not below half the vector (2 S > nc)
//             passes its chunks on.
// Golden:     model/dkv_had.py::had_order
// Latency:    S chunks, plus an adder depth
// Loops:      had_sdf_t: II=1
// Interfaces: chunks in [stream]: in;
//             chunks out [stream]: out;
//             count [static]: nc
// Parameters: W_E, HAD_SHARE
template <int S, typename IN, typename OUT>
static void had_sdf(IN &in, OUT &out, hw_t nc) {
  static hv_t A[S], B[S];
  const bool on = (hw_t)(2 * S) <= nc;
had_sdf_t:
  for (hw_t t = 0; t < (on ? (hw_t)(nc + S) : nc); t++) {
    DK_PIPELINE();
    DK_DEP2(A);
    DK_DEP2(B);
    const hv_t x = t < nc ? in.read() : (hv_t)0;
    if (!on) {
      out.write(x);
    } else {
      const hw_t addr = t & (hw_t)(S - 1);
      const bool second = (t & (hw_t)S) != 0;
      const hv_t a = A[addr];
      hv_t b;
      if (second) {
        b = x;
        B[addr] = x;
      } else {
        b = B[addr];
        if (t < nc) A[addr] = x;
      }
      const hv_t y = had_lanes(a, b, !second);
      if (t >= (hw_t)S) out.write(y);
    }
  }
}

// Stage:      had_norm
// Function:   ftz(y * c) per lane, c the normalisation of n (HAD_NORM_TAB: dk_emu.had_inv);
//             bad when a product is non-finite (a non-finite sum anywhere in the stages
//             reaches some output, so the outputs are where it is tested).
// Golden:     model/dkv_had.py::had_order
// Latency:    the multiplier's depth
// Interfaces: chunk [level]: y;
//             constant [static]: c;
//             non-finite [level]: bad;
//             result [level]: return
// Parameters: W_E, HAD_SHARE
static hv_t had_norm(hv_t y, fb_t c, bool &bad) {
  hv_t o = 0;
  bool nf = false;
  for (int l = 0; l < HAD_LC; l++) {
    HLS_UNROLL();
    const fb_t v = fmul_z((fb_t)y(32 * l + 31, 32 * l), c);
    nf = nf | f_nf(v);
    o(32 * l + 31, 32 * l) = v;
  }
  bad = nf;
  return o;
}

// Stage:      had_out
// Function:   The output side: the transform's chunks times the normalisation c
//             (had_norm), HAD_SHARE of them shifted into each word of mh, last on the
//             final word, the final one the stub word after a non-finite product (3);
//             with the frame's verdict false the chunks are dropped and the one-word stub
//             is written instead (8).
// Golden:     model/dk_elem.py::had_task
// Latency:    nw HAD_SHARE cycles plus the multiplier's depth
// Loops:      had_ow: II=1
// Interfaces: chunks [stream]: in;
//             verdict [stream]: ok;
//             mh [stream]: mh;
//             settings [static]: nw, c;
//             flags [level]: bad, frame
// Parameters: W_E, HAD_SHARE
template <typename IN, typename OK, typename MH>
static void had_out(IN &in, OK &ok, MH &mh,
                    hw_t nw, fb_t c, bool &bad, bool &frame) {
  const bool good = ok.read();
  bool nf = false;
  HLS_UINT(VEC_W) acc = 0;
  const hw_t nc = (hw_t)(nw * HAD_SHARE);
had_ow:
  for (hw_t t = 0; t < nc; t++) {
    DK_PIPELINE();
    bool nfc = false;
    const hv_t o = had_norm(in.read(), c, nfc);
    nf = nf | nfc;
#if HAD_SHARE > 1
    acc = (acc >> HAD_CW) | ((HLS_UINT(VEC_W))o << (VEC_W - HAD_CW));
#else
    acc = o;
#endif
    if ((t & (hw_t)(HAD_SHARE - 1)) == (hw_t)(HAD_SHARE - 1)) {
      const bool fin = t == (hw_t)(nc - 1);
      vec_t w = acc;
      w[VEC_W] = fin;
      if (good) mh.write(fin && nf ? stub_vec() : w);
    }
  }
  if (!good) mh.write(stub_vec());
  bad = good && nf;
  frame = !good;
}

// Stage:      had_stream
// Function:   One HAD of n = nw W_E elements as one pass of processes joined by streams
//             (a dataflow region): had_in, had_chunkp (the stages inside a chunk), the
//             stages of step 1, 2, ..., HCHUNKS / 2 chunks, had_out. The steps' delays add
//             to one chunk less than the vector, so the first output chunk leaves with the
//             last input chunk, and every process takes a chunk a cycle. DEFECT = 5 runs
//             the stages in reverse (the widest step first, the in-chunk ones last).
// Golden:     model/dkv_had.py::had_order
// Latency:    2 n / HAD_LC - 1 cycles plus the processes' depths, from the last input
//             word n / HAD_LC
// Interfaces: mq [stream]: mq;
//             mh [stream]: mh;
//             count [static]: n;
//             flags [level]: bad, frame
// Parameters: W_E, HAD_SHARE, DEFECT
template <typename MQ, typename MH>
static void had_stream(MQ &mq, MH &mh, len_t n, bool &bad,
                       bool &frame) {
  DK_DATAFLOW();  // one process a stage, all at once
  HAD_CH(hv_t, s0) HAD_CH(hv_t, s1) HAD_CH(hv_t, s2) HAD_CH(hv_t, s3) HAD_CH(hv_t, s4)
  HAD_CH(hv_t, s5) HAD_CH(hv_t, s6) HAD_CH(hv_t, s7) HAD_CH(hv_t, s8) HAD_CH(hv_t, s9)
  HAD_CH(hv_t, s10) HAD_CH(bool, ok)
#if HCHUNKS >= 1024
  HAD_CH(hv_t, s11)
#endif
#if HCHUNKS >= 2048
  HAD_CH(hv_t, s12)
#endif
#if HCHUNKS >= 4096
  HAD_CH(hv_t, s13)
#endif
#if HCHUNKS >= 8192
  HAD_CH(hv_t, s14)
#endif
  const hw_t nw = (hw_t)(n / W_E);
  const hw_t nc = (hw_t)(nw * HAD_SHARE);
  const fb_t c = (fb_t)HAD_NORM_TAB[31 - n.countLeadingZeros()];
#if DEFECT == 5
  had_in(mq, HAD_SLAST, ok, nw);
#if HCHUNKS >= 8192
  had_sdf<4096>(s14, s13, nc);
#endif
#if HCHUNKS >= 4096
  had_sdf<2048>(s13, s12, nc);
#endif
#if HCHUNKS >= 2048
  had_sdf<1024>(s12, s11, nc);
#endif
#if HCHUNKS >= 1024
  had_sdf<512>(s11, s10, nc);
#endif
  had_sdf<256>(s10, s9, nc);
  had_sdf<128>(s9, s8, nc);
  had_sdf<64>(s8, s7, nc);
  had_sdf<32>(s7, s6, nc);
  had_sdf<16>(s6, s5, nc);
  had_sdf<8>(s5, s4, nc);
  had_sdf<4>(s4, s3, nc);
  had_sdf<2>(s3, s2, nc);
  had_x1(s2, s1, nc);
  had_chunkp(s1, s0, nc);
  had_out(s0, ok, mh, nw, c, bad, frame);
#else
  had_in(mq, s0, ok, nw);
  had_chunkp(s0, s1, nc);
  had_x1(s1, s2, nc);
  had_sdf<2>(s2, s3, nc);
  had_sdf<4>(s3, s4, nc);
  had_sdf<8>(s4, s5, nc);
  had_sdf<16>(s5, s6, nc);
  had_sdf<32>(s6, s7, nc);
  had_sdf<64>(s7, s8, nc);
  had_sdf<128>(s8, s9, nc);
  had_sdf<256>(s9, s10, nc);
#if HCHUNKS >= 1024
  had_sdf<512>(s10, s11, nc);
#endif
#if HCHUNKS >= 2048
  had_sdf<1024>(s11, s12, nc);
#endif
#if HCHUNKS >= 4096
  had_sdf<2048>(s12, s13, nc);
#endif
#if HCHUNKS >= 8192
  had_sdf<4096>(s13, s14, nc);
#endif
  had_out(HAD_SLAST, ok, mh, nw, c, bad, frame);
#endif
}

// Stage:      had_task
// Function:   The task: one command at a time until END; HAD streams the vector through
//             had_stream and answers with its status (0, 3; a misframed vector: the stub,
//             8); a refused HAD reads its frame to last and writes a stub (7); another
//             opcode reads and writes nothing (7); END with the commands before it.
// Golden:     model/dk_elem.py::had_task
// Latency:    per HAD: 2 n / HAD_LC - 1 cycles plus the pipeline depth and a few
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             mq [stream]: mq;
//             mh [stream]: mh
// Parameters: none
template <typename CMD, typename DONE, typename MQ, typename MH>
static void had_task(CMD &cmd, DONE &done,
                     MQ &mq, MH &mh) {
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_HAD, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (had_ok(c) && !vd) {
      bool bad = false, frame = false;
      had_stream(mq, mh, c.arg1, bad, frame);
      st = status_of(frame, bad);
    } else if (c.opcode == OP_HAD) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      drain_vec(mq);
      mh.write(stub_vec());
    }
    done.write(done_word(c, UNIT_HAD, st, 0));
  }
}
#endif
