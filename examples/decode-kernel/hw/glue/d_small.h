// d_embed (its compute half) and d_anorm: two small element tasks the kernel contract gives
// to dk-elem, which does not build them (units.md); built here with dk-elem's own
// float functions (dk_own.h, dk_fp.h, vendored at the pinned commit), so their bits are the
// emulator's by the same functions dk-elem checked. Stream words of dk_words.h.
#ifndef DK_SMALL_H
#define DK_SMALL_H
#include "dk_own.h"

// The rates and stores of d_anorm, in the core (TAPA reads no directives file): pragmas
// under Vitis HLS and TAPA's compile, empty under g++.
//   DS_PIPELINE()  the enclosing loop at II = 1, stall style
//   DS_REGS(v)     a small array as registers (a query's HEAD_DIM accumulators)
//   DS_BANK(v)     the outputs' store banked by lane (dimension 2): W_E a cycle
//   DS_BANK1(v)    the same for a one-dimensional store
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_)
#define DS_PRAGMA_(x) _Pragma(#x)
#define DS_PRAGMA(x) DS_PRAGMA_(x)
#define DS_PIPELINE() DS_PRAGMA(HLS pipeline II = 1 style = stp)
#define DS_REGS(v) DS_PRAGMA(HLS array_partition variable = v type = complete)
#define DS_BANK(v) DS_PRAGMA(HLS array_partition variable = v type = cyclic factor = W_E dim = 2)
#define DS_BANK1(v) DS_PRAGMA(HLS array_partition variable = v type = cyclic factor = W_E)
#else
#define DS_PIPELINE()
#define DS_REGS(v)
#define DS_BANK(v)
#define DS_BANK1(v)
#endif

#define AN_LANES 4                   // d_anorm's product lanes (HEAD_DIM is a multiple of 4)
#define UNIT_EMBED 1
#define UNIT_ANORM 14
#define EMB_HDR_W 256                // a row's header word and its code words (S38 emb_row)
typedef HLS_UINT(EMB_HDR_W + 1) erow_t;
typedef HLS_UINT(257) aout_t;      // a 256-bit beat and last (S27 aout)
typedef aout_t beat_t;             // the sims' name for it
#define ST_ENGINE 6

// A stub on a 512-bit vector stream (contract 3.2, 3.9 point 9): one word, last, every
// lane 0xFFFFFFFF (a NaN, never legal data)
static inline vec_t vec_stub() {
  vec_t w = 0;
  for (int i = 0; i < W_E; i++) w(32 * i + 31, 32 * i) = 0xFFFFFFFFu;
  w[VEC_W] = 1;
  return w;
}

// Stage:      embed_task
// Function:   d_embed's compute half (contract 6.1 embed; 3.9 rules): per EMBED, the
//             embedding row from e_rd (S39: header word [15:0] m, [23:16] e int8, then
//             D_MAX / 32 code words, 32 int8 a word) read to its last into a buffer, then
//             h[c] = f32(code[c]) x t, t = ldexp(f32(m), -e), flushed, on emb_h (W_E lanes
//             a word, last on the final word). Status, fixed before the first output word,
//             in the contract's order: 7 when arg1 is not D_MAX, 8 when the row is not
//             1 + D_MAX / 32 words (e_rd's stub is one word), 3 on a non-finite value;
//             nonzero, or a void command (answered 0): a stub on emb_h. Any other opcode
//             reads and writes nothing and answers 7. END answers with the commands run.
// Golden:     model/dk_emu.py::DkEmulator.embed_row; model/dk_graph.py::plan
// Latency:    the row's words in, then D_MAX / W_E words out
// Loops:      emb_cmd: II=none; emb_in: II=1; emb_word: II=1
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             emb_row [stream]: emb_row;
//             emb_h [stream]: emb_h
// Parameters: D_MAX, W_E
template <typename CMD, typename DONE, typename ROW, typename H>
static void embed_task(CMD &cmd, DONE &done, ROW &emb_row, H &emb_h) {
  HLS_UINT(64) count = 0;
  static erow_t buf[1 + D_MAX / 32];
emb_cmd:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_EMBED, ST_OK, count));
      return;
    }
    count++;
    if (c.opcode != 1) {  // EMBED is 1; an opcode it does not have names no frame
      done.write(done_word(c, UNIT_EMBED, ST_REFUSED, 0));
      continue;
    }
    int words = 0;
  emb_in:
    for (;;) {  // to last, whatever the count (a short or long row is status 8)
      const erow_t w = emb_row.read();
      if (words < 1 + D_MAX / 32) buf[words] = w;
      words++;
      if (w[EMB_HDR_W]) break;
    }
    const bool refused = (uint32_t)c.arg1 != (uint32_t)D_MAX;
    const bool frame = words != 1 + D_MAX / 32;
    const fb_t t = ldexp_own(i2f_own((HLS_INT(64))(HLS_UINT(16))buf[0](15, 0)),
                             (HLS_INT(8))buf[0](23, 16));
    bool nf = false;
    static vec_t o[D_MAX / W_E];
  emb_word:
    for (int i = 0; i < D_MAX && !refused && !frame; i++) {
      const erow_t cw = buf[1 + i / 32];
      const HLS_INT(8) code = (HLS_INT(8))cw(8 * (i % 32) + 7, 8 * (i % 32));
      const fb_t v = fmul_z(i2f_own((HLS_INT(64))code), t);
      nf = nf || f_nf(v);
      o[i / W_E](32 * (i % W_E) + 31, 32 * (i % W_E)) = v;
    }
    const byte_t st = refused ? (byte_t)ST_REFUSED : frame ? (byte_t)ST_FRAME
                      : nf ? (byte_t)ST_NONFINITE : (byte_t)ST_OK;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (vd || st != ST_OK) {
      emb_h.write(vec_stub());
    } else {
    emb_out:
      for (int k = 0; k < D_MAX / W_E; k++) {
        vec_t w = o[k];
        w[VEC_W] = k == D_MAX / W_E - 1;
        emb_h.write(w);
      }
    }
    done.write(done_word(c, UNIT_EMBED, vd ? (byte_t)ST_OK : st, 0));
  }
}

// Stage:      anorm_frame
// Function:   One engine frame of G_Q queries read to its last: per query HEAD_DIM int64
//             acc (4 a beat), then a beat with den; o[g][c] = ftz(f32(acc) x t), t =
//             ftz(f32(sigma) x recip(f32(den))) (contract 6.1 attn_norm) into out (head
//             order); flags: a frame not 17 G_Q beats long (the adapter's stub is one beat)
//             or a stub sigma (0xFFFFFFFF, S28): 8; a den of 0: 6; a non-finite value: 3.
//             A query at a time: its beats into registers, a beat a cycle (an_beat); then,
//             once its den beat is in, the reciprocal once and the products AN_LANES a
//             cycle (an_mul: four int-to-float and multiply lanes, each trip's lanes selected
//             into registers one trip ahead of their conversion and product: the select on
//             the trip counter sat at the head of the kernel's worst routed d_anorm paths,
//             a project note; W_E lanes came out of
//             csynth at about 100k LUT for a quarter of the cycles saved). A frame that ends early leaves the query it ends in unfinished (no
//             den beat, no products); beats past the frame's length are read and dropped
//             (an_tail). The frame's flag is its beat count.
// Golden:     model/dk_emu.py::attn_norm
// Latency:    per query HEAD_DIM / 4 + 1 beats, recip_own's 25 cycles and HEAD_DIM /
//             AN_LANES + 1 product cycles: about 66 cycles a query, 264 a frame at G_Q 4,
//             HEAD_DIM 64
// Loops:      an_query: II=none (one query a trip); an_beat: II=1; an_mul: II=1;
//             an_tail: II=1
// Interfaces: aout [stream]: aout;
//             engine [static]: e;
//             sigma [static]: sigma;
//             results [memory]: out;
//             flags [level]: zero_den, bad, frame
// Parameters: HEAD_DIM, G_Q, AN_LANES
template <int E, typename AOUT>
static void anorm_frame(AOUT &aout, int e, fb_t sigma, fb_t out[G_Q * HEAD_DIM],
                        bool &zero_den, bool &bad, bool &frame) {
  const int qb = HEAD_DIM / 4 + 1;   // beats a query
  HLS_INT(64) acc[HEAD_DIM];
  DS_REGS(acc)
  frame = frame || (uint32_t)sigma == 0xFFFFFFFFu;
  int beats = 0;
  bool last = false;
an_query:
  for (int g = 0; g < G_Q && !last; g++) {
    HLS_INT(64) den = 0;
    bool have_den = false;
  an_beat:
    for (int k = 0; k < qb && !last; k++) {
      DS_PIPELINE()
      aout_t w = 0;  // engine e's stream (each stream its own port: no handle is passed)
      for (int k2 = 0; k2 < E; k2++) {
        HLS_UNROLL();
        if (k2 == e) w = aout[k2].read();
      }
      if (k < qb - 1) {
        for (int i = 0; i < 4; i++) {
          HLS_UNROLL();
          acc[4 * k + i] = (HLS_INT(64))w(64 * i + 63, 64 * i);
        }
      } else {
        den = (HLS_INT(64))w(63, 0);
        have_den = true;
      }
      last = w[256] == 1;
      beats++;
    }
    if (have_den) {
      zero_den = zero_den || den == 0;
      const fb_t t = fmul_z(sigma, recip_own(i2f_own(den)));
      HLS_INT(64) sel[AN_LANES];      // the lanes of the trip before, selected into registers
      DS_REGS(sel)
    an_mul:
      for (int k = 0; k <= HEAD_DIM / AN_LANES; k++) {
        DS_PIPELINE()
        bool nf = false;
        for (int l = 0; l < AN_LANES; l++) {
          HLS_UNROLL();
          if (k > 0) {                  // the products of trip k - 1's lanes
            const fb_t o = fmul_z(i2f_own(sel[l]), t);
            nf = nf || f_nf(o);
            out[g * HEAD_DIM + (k - 1) * AN_LANES + l] = o;
          }
          if (k < HEAD_DIM / AN_LANES) sel[l] = acc[k * AN_LANES + l];
        }
        bad = bad || nf;
      }
    }
  }
an_tail:
  while (!last) {  // a frame longer than its length: read to its last
    DS_PIPELINE()
    aout_t w = 0;
    for (int k2 = 0; k2 < E; k2++) {
      HLS_UNROLL();
      if (k2 == e) w = aout[k2].read();
    }
    last = w[256] == 1;
    beats++;
  }
  frame = frame || beats != G_Q * qb;
}

// Stage:      anorm_task
// Function:   d_anorm (contract 1.2, 2.3; 3.9 rules): per ANORM, arg1 (N_KV) frames read
//             to last, round-robin (C11: frame j from engine j mod E), each with its asig
//             word; then the N_HEADS x HEAD_DIM outputs on aq in head order, W_E lanes a
//             word, last on the final word. Status, fixed before the first output word: 7
//             when arg1 is not N_KV, 8 for a misframed or stub input, 6 for a den of 0, 3
//             for a non-finite value; nonzero, or a void command (answered 0): a stub on aq.
//             DRAIN (status 1, 3.9 point 6): arg1 frames per engine read to last, engine by
//             engine a round, nothing written, answered 0. Any other opcode reads and writes
//             nothing and answers 7. END answers with the commands run.
// Golden:     model/dk_emu.py::DkEmulator.attn_norm; model/dk_graph.py::plan
// Latency:    the frames' beats plus N_HEADS HEAD_DIM / W_E words
// Loops:      an_cmd: II=none; an_frame: II=none (one frame a trip); an_out: II=1 (a word a
//             cycle);
//             an_drain: II=none
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             aout [stream]: aout;
//             asig [stream]: asig;
//             aq [stream]: aq
// Parameters: HEAD_DIM, G_Q, W_E
template <int E, int NKV, typename CMD, typename DONE, typename AOUT, typename ASIG, typename AQ>
static void anorm_task(CMD &cmd, DONE &done, AOUT &aout, ASIG &asig, AQ &aq) {
  // not static: Vitis names a static store after its (template) function, and writes no
  // file for a module whose name passes 255 characters (a framework limitation noted by the study). Every word is
  // written before it is read: an_out runs only after NKV complete frames.
  fb_t o[NKV][G_Q * HEAD_DIM];
  DS_BANK(o)
  HLS_UINT(64) count = 0;
an_cmd:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_ANORM, ST_OK, count));
      return;
    }
    count++;
    if (c.opcode == 2) {  // DRAIN
      fb_t sink[G_Q * HEAD_DIM];
      DS_BANK1(sink)
      bool z = false, nb = false, fr = false;
      // Round by round: frame f of every engine in turn, then frame f + 1 (kernel contract
      // 3.9 point 6 at a9f2949, the ATTN order; d_qkv's DRAIN at dk-qkv 8094eff sends
      // them so). The two ends must use ONE order: with d_qkv feeding engine by engine
      // (3ebdc16) and this loop reading round by round, the bounded FIFOs closed a chain
      // at l1b's 64 frames an engine (the kernel's co-simulation, the study's design log 2026-11-28).
    an_drain:
      for (uint32_t f = 0; f < (uint32_t)c.arg1; f++)
        for (int e = 0; e < E; e++) anorm_frame<E>(aout, e, 0, sink, z, nb, fr);
      done.write(done_word(c, UNIT_ANORM, ST_OK, 0));
      continue;
    }
    if (c.opcode != 1) {
      done.write(done_word(c, UNIT_ANORM, ST_REFUSED, 0));
      continue;
    }
    bool zero_den = false, bad = false, frame = false;
  an_frame:
    for (int j = 0; j < NKV; j++) anorm_frame<E>(aout, j % E, asig.read(), o[j], zero_den, bad,
                                                 frame);
    const bool refused = (uint32_t)c.arg1 != (uint32_t)NKV;
    const byte_t st = refused ? (byte_t)ST_REFUSED : frame ? (byte_t)ST_FRAME
                      : zero_den ? (byte_t)ST_ENGINE : bad ? (byte_t)ST_NONFINITE
                      : (byte_t)ST_OK;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (vd || st != ST_OK) {
      aq.write(vec_stub());
    } else {
      const int fw = G_Q * HEAD_DIM / W_E;  // words a frame's outputs make
    an_out:
      for (int j = 0; j < NKV; j++) {
        for (int wi = 0; wi < fw; wi++) {
          DS_PIPELINE()
          vec_t w = 0;
          for (int l = 0; l < W_E; l++) {
            HLS_UNROLL();
            w(32 * l + 31, 32 * l) = o[j][wi * W_E + l];
          }
          w[VEC_W] = j == NKV - 1 && wi == fw - 1;
          aq.write(w);
        }
      }
    }
    done.write(done_word(c, UNIT_ANORM, vd ? (byte_t)ST_OK : st, 0));
  }
}
#endif
