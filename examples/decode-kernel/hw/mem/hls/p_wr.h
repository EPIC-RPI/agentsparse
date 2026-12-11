// p_wr: the probe and token dump writer on DDR[1] (kernel contract 1.2 d_probe, 2.3, 3.8,
// S29-S33, C25). The memory half of d_probe under C8: per command it reads one probe frame
// and writes it into step s's record of the dump buffer, whole beats; TOKEN writes the
// record's word 0 (token, the token fed, top-2, step, magic). One invocation a call.
#ifndef P_WR_H
#define P_WR_H
#include "mem_words.h"

namespace dkm {  // this study's names (see mem_words.h)

#define OP_TOKIN 1
#define OP_BLOCK_IN 2
#define OP_TAP 3
#define OP_QCODES 4
#define OP_TOKEN 5
#define REC_MAGIC 0x544B5244u
#define VEC_BEATS (D_MODEL / 8)                          // block_in[s, l]: D_MODEL f32
#define QC_BEATS (G_Q * HEAD_DIM / 32)                   // one frame's query codes
typedef HLS_UINT(513) pvec_t;   // S29 pr_h: 16 f32 lanes, last at bit 512
typedef HLS_UINT(257) ptap_t;   // S30 pr_tap, S31 pr_q: 256 bits, last at bit 256
typedef HLS_UINT(256) ptok_t;   // S32 pr_tok
typedef HLS_UINT(32) ptin_t;    // S33 pr_tokin

// Stage:      p_site_bytes
// Function:   The codes of an activation site (contract 3.8, S8): 0 attn_in D_MODEL, 1 o_in
//             N_HEADS HEAD_DIM, 2 mlp_in D_MODEL, 3 down_in D_FF, 4 head_in D_MODEL.
// Golden:     model/dk_mem.py::p_layout
// Latency:    combinational
// Interfaces: site [level]: site;
//             codes [level]: return
// Parameters: D_MODEL, D_FF, N_HEADS, HEAD_DIM
static inline HLS_UINT(32) p_site_bytes(byte_t site) {
  return site == 1 ? (HLS_UINT(32))(N_HEADS * HEAD_DIM)
         : site == 3 ? (HLS_UINT(32))D_FF : (HLS_UINT(32))D_MODEL;
}

// Stage:      p_layer_bytes
// Function:   The bytes of one layer's level-2 probes (contract 3.8): the attn_in, o_in,
//             mlp_in and down_in taps (a header word and the codes each) and the N_KV
//             frames' query codes.
// Golden:     model/dk_mem.py::p_layout
// Latency:    combinational (a constant)
// Interfaces: bytes [level]: return
// Parameters: D_MODEL, D_FF, N_HEADS, N_KV, G_Q, HEAD_DIM
static inline HLS_UINT(32) p_layer_bytes() {
  return 4 * 32 + 2 * D_MODEL + N_HEADS * HEAD_DIM + D_FF + N_KV * G_Q * HEAD_DIM;
}

// Stage:      p_rec_bytes
// Function:   REC_BYTES(probe) of contract 3.8: 32; plus (L + 1) D_MODEL f32 at level 1;
//             plus, at level 2, every layer's p_layer_bytes and the head_in tap.
// Golden:     model/dk_mem.py::p_layout
// Latency:    combinational
// Interfaces: level [level]: probe;
//             bytes [level]: return
// Parameters: N_LAYERS, D_MODEL
static inline HLS_UINT(32) p_rec_bytes(HLS_UINT(32) probe) {
  const HLS_UINT(32) l1 = 32 + (N_LAYERS + 1) * 4 * D_MODEL;
  return probe == 0 ? (HLS_UINT(32))32
         : probe == 1 ? l1 : (HLS_UINT(32))(l1 + N_LAYERS * p_layer_bytes() + 32 + D_MODEL);
}

// Stage:      p_offset
// Function:   The byte offset inside a record of a command's frame (contract 3.8):
//             BLOCK_IN l at 32 + 4 D_MODEL l; per layer l at level 2, from 32 + 4 D_MODEL
//             (L + 1) + l p_layer_bytes: attn_in tap, q_codes, o_in tap, mlp_in tap,
//             down_in tap; the head_in tap after the last layer.
// Golden:     model/dk_mem.py::p_layout
// Latency:    combinational
// Interfaces: command [level]: c;
//             offset [level]: return
// Parameters: N_LAYERS, D_MODEL, N_HEADS, HEAD_DIM, N_KV, G_Q
static inline HLS_UINT(32) p_offset(const cmd_s &c) {
  const HLS_UINT(32) l2 = 32 + (N_LAYERS + 1) * 4 * D_MODEL + c.layer * p_layer_bytes();
  const HLS_UINT(32) qc = N_KV * G_Q * HEAD_DIM;
  if (c.opcode == OP_BLOCK_IN) return 32 + 4 * D_MODEL * (HLS_UINT(32))c.layer;
  if (c.opcode == OP_QCODES) return l2 + 32 + D_MODEL;
  if (c.arg0 == 0) return l2;
  if (c.arg0 == 1) return l2 + 32 + D_MODEL + qc;
  if (c.arg0 == 2) return l2 + 32 + D_MODEL + qc + 32 + N_HEADS * HEAD_DIM;
  if (c.arg0 == 3) return l2 + 2 * (32 + D_MODEL) + qc + 32 + N_HEADS * HEAD_DIM;
  return 32 + (N_LAYERS + 1) * 4 * D_MODEL + N_LAYERS * p_layer_bytes();  // head_in
}

// Stage:      p_write
// Function:   One beat to the write channels at beat index a, and the write responses
//             taken meanwhile (each acknowledges `resp + 1` beats); blocking.
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    1 cycle while the channels take it
// Interfaces: write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wr;
//             beat [level]: a, d;
//             acknowledged [level]: acked
// Parameters: none
template <class WA, class WD, class WR>
static inline void p_write(WA &wa, WD &wd, WR &wr, baddr_t a, beat_t d, HLS_UINT(32) &acked) {
  wa.write((uint64_t)a);
  wd.write(d);
  uint8_t x;
  if (NB_READ(wr, x)) acked += (HLS_UINT(32))x + 1;
}

// Stage:      p_frame
// Function:   Reads one frame of a beat-wide probe stream to its last and writes its words
//             as consecutive beats from beat index a, at most `want` of them, and only
//             when `ok`; returns the words read (the caller checks them against `want`).
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    the frame's words, one a cycle while the write channels take them
// Loops:      p_frame_words: II=1
// Interfaces: frame [stream]: s;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wr;
//             where [static]: a, want, ok;
//             written [level]: n_wr, acked
// Parameters: none
template <class S, class WA, class WD, class WR>
static HLS_UINT(32) p_frame(S &s, WA &wa, WD &wd, WR &wr, baddr_t a, HLS_UINT(32) want, bool ok,
                            HLS_UINT(32) &n_wr, HLS_UINT(32) &acked) {
  HLS_UINT(32) n = 0;
p_frame_words:
  for (bool more = true; more;) {
    DK_PIPELINE();
    const ptap_t w = s.read();
    more = w[256] == 0;
    if (ok && n < want && (more || n == want - 1)) {  // a word whose last comes early
                                                      // (a stub) is not written
      p_write(wa, wd, wr, a + n, (beat_t)w(255, 0), acked);
      n_wr++;
    }
    n++;
  }
  return n;
}

// Stage:      p_vec_frame
// Function:   Reads one S29 vector frame to its last and writes each 512-bit word as two
//             beats (lanes 0 to 7 first) from beat index a, at most `want` words, only when
//             `ok`; returns the words read.
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    two cycles a word while the write channels take them
// Loops:      p_vec_words: one word a trip
// Interfaces: frame [stream]: s;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wr;
//             where [static]: a, want, ok;
//             written [level]: n_wr, acked
// Parameters: none
template <class S, class WA, class WD, class WR>
static HLS_UINT(32) p_vec_frame(S &s, WA &wa, WD &wd, WR &wr, baddr_t a, HLS_UINT(32) want,
                                bool ok, HLS_UINT(32) &n_wr, HLS_UINT(32) &acked) {
  HLS_UINT(32) n = 0;
p_vec_words:
  for (bool more = true; more;) {
    const pvec_t w = s.read();
    more = w[512] == 0;
    if (ok && n < want && (more || n == want - 1)) {
      p_write(wa, wd, wr, a + 2 * n, (beat_t)w(255, 0), acked);
      p_write(wa, wd, wr, a + 2 * n + 1, (beat_t)w(511, 256), acked);
      n_wr += 2;
    }
    n++;
  }
  return n;
}

// Stage:      p_word0
// Function:   A record's word 0 (contract 3.8): token u32, token_in u32, top1 f32, id1 u32,
//             top2 f32, id2 u32, step u32, magic 0x544B5244, from the S32 word, the held
//             S33 token and the command's step.
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    combinational
// Interfaces: token word [level]: t;
//             token fed [level]: tin;
//             step [level]: step;
//             word [level]: return
// Parameters: none
static inline beat_t p_word0(const ptok_t &t, ptin_t tin, len_t step) {
  beat_t w = 0;
  w(31, 0) = t(31, 0);
  w(63, 32) = tin;
  w(191, 64) = t(159, 32);
  w(223, 192) = step;
  w(255, 224) = REC_MAGIC;
  return w;
}

// Stage:      p_wr_task
// Function:   Commands until END. TOKIN holds the step's input token (S33); BLOCK_IN l
//             writes block_in[s, l] (S29, D_MODEL f32; level 1 or more); TAP (arg0 the
//             site) writes the site's S30 frame, header word and codes (level 2); QCODES
//             writes the N_KV frames' query codes (S31; level 2); TOKEN writes word 0
//             (S32 and the held token). Every input frame is read to its last whatever the
//             status (contract 3.9); a frame whose length is not its count is status 8 and
//             writes at most its count's beats; a command the record has no room for at
//             this probe level, or an opcode p_wr does not have, is status 7 (the latter
//             reads nothing). The done token follows the write responses of the command's
//             beats; END answers one token, the bytes written, with the call's first
//             nonzero status.
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    the sum of its commands
// Loops:      p_cmds: one command a trip; p_drain: one response a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             block inputs [stream]: pr_h;
//             taps [stream]: pr_tap;
//             query codes [stream]: pr_q;
//             tokens [stream]: pr_tok;
//             tokens fed [stream]: pr_tokin;
//             write address [stream]: wa;
//             write data [stream]: wd;
//             write responses [stream]: wr;
//             level [static]: probe
// Parameters: N_KV
template <class CMD, class DONE, class PH, class PT, class PQ, class PK, class PI, class WA,
          class WD, class WR>
static void p_wr_task(CMD &cmd, DONE &done, PH &pr_h, PT &pr_tap, PQ &pr_q, PK &pr_tok,
                      PI &pr_tokin, WA &wa, WD &wd, WR &wr, HLS_UINT(32) probe) {
  DK_INLINE();  // else Vitis names the instance after its ten stream types and fails
                // writing the report of so long a name (tapa compile, T7)
  HLS_UINT(32) n_wr = 0, acked = 0;
  ptin_t tin = 0;
  byte_t first = ST_OK;
  const HLS_UINT(32) rec = p_rec_bytes(probe);
p_cmds:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    const baddr_t base = ((baddr_t)c.step * rec + p_offset(c)) / BEAT_BYTES;
    const bool live = (c.flags & FLAG_VOID) == 0;  // a void command writes nothing
    byte_t st = ST_OK;
    if (c.opcode == OP_TOKIN) {
      tin = pr_tokin.read();
      if (tin == 0xFFFFFFFFu) st = ST_FRAME;  // S33's stub
    } else if (c.opcode == OP_TOKEN) {
      const ptok_t t = pr_tok.read();
      if (t[255]) st = ST_FRAME;  // S32's stub bit: no record
      if (live && !t[255]) {
        p_write(wa, wd, wr, (baddr_t)c.step * rec / BEAT_BYTES, p_word0(t, tin, c.step),
                acked);
        n_wr++;
      }
    } else if (c.opcode == OP_BLOCK_IN) {
      const bool ok = live && probe >= 1 && c.layer <= N_LAYERS;
      const HLS_UINT(32) n =
          p_vec_frame(pr_h, wa, wd, wr, base, D_MODEL / W_E, ok, n_wr, acked);
      st = !ok ? (byte_t)ST_REFUSED : n != D_MODEL / W_E ? (byte_t)ST_FRAME : (byte_t)ST_OK;
    } else if (c.opcode == OP_TAP) {
      const bool ok = live && probe == 2 && c.arg0 <= 4 && (c.arg0 == 4 || c.layer < N_LAYERS);
      const HLS_UINT(32) want = 1 + p_site_bytes(c.arg0) / 32;
      const HLS_UINT(32) n = p_frame(pr_tap, wa, wd, wr, base, want, ok, n_wr, acked);
      st = !ok ? (byte_t)ST_REFUSED : n != want ? (byte_t)ST_FRAME : (byte_t)ST_OK;
    } else if (c.opcode == OP_QCODES) {
      const bool ok = live && probe == 2 && c.layer < N_LAYERS;
      for (HLS_UINT(8) f = 0; f < N_KV; f++) {
        const HLS_UINT(32) n =
            p_frame(pr_q, wa, wd, wr, base + f * QC_BEATS, QC_BEATS, ok, n_wr, acked);
        if (ok && n != QC_BEATS && st == ST_OK) st = ST_FRAME;
      }
      if (!ok) st = ST_REFUSED;
    } else {
      st = ST_REFUSED;
    }
    if (!live) st = ST_OK;  // a void command answers 0 (a review)
  p_drain:
    while (acked < n_wr) {
      uint8_t x;
      if (NB_READ(wr, x)) acked += (HLS_UINT(32))x + 1;
    }
    done.write(done_word(UNIT_PROBE, st, c.phase, c.layer, 0));
    if (first == ST_OK) first = st;
  }
  done.write(done_word(UNIT_PROBE, first, PH_END, 0, (HLS_UINT(64))n_wr * BEAT_BYTES));
}
}  // namespace dkm
#endif
