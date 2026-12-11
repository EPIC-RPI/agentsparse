// d_qkv: the key, value and query quantisers of one ATTN phase, the K/V append words and
// the attention frames (kernel contract decode-kernel/contract.md 1.2, 2.2, 2.3, 3.2
// S16/S17/S18/S22/S28/S31/S40, 3.5 "Frames" and "Append", 3.7, 3.9; emulator k_quant,
// v_quant, sv_quant, q_quant, dk_fp.kappa_fixed; frames as dk_graph.plan's d_qkv).
// Portable core: plain C++ and hls_compat.h, no vendor header (H1-H3); every stage a
// template over its stream types, so the Vitis top and the TAPA task share it. What makes a
// loop take a word a cycle is written here as macros that are pragmas under Vitis HLS and
// TAPA's compile and empty under g++ (dk_words.h's DK_ macros, as dk-elem: TAPA reads
// no directives file). Everything is in namespace dkq (dk-seq a framework limitation noted by the study).
#ifndef D_QKV_H
#define D_QKV_H
#include "dk_own.h"

#define UNIT_QKV 9
#define OP_BUILD 1
#define OP_DRAIN 2
#define KW 256                          // a beat's data bits (S17, S22, S31, S40)
#define HEAD_ROWS ((G_Q + 2) * HEAD_DIM)  // a KV head's group of rows in S16 (C4)
#define QN (G_Q * HEAD_DIM)              // query codes of a frame
#define ENT_WORDS (KVT_WORDS / N_KV)     // words of one kvtab entry (3.7)
#define SK_WORDS (HEAD_DIM / 8)          // words of HEAD_DIM binary32 scales
#define QKV_WORDS (QKV_ROWS / W_E)
#define F_127 0x42FE0000u                // f32(127)
#define F_INV127 0x3C010204u             // f32(1 / 127)
#define SV_STUB 0xFFFFFFFFu              // S28's stub (3.2)
#define PORT_MASK 0x0FFFFFFFu            // the port tag, bits 30:28 (C10), cleared

// The code arrays of one BUILD banked 32 a word (one S17 or S22 word reads 32 codes at
// once: without it the word loops run at II = 16 on a two-port memory).
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_)
#define QKV_WORD_BANKS(v) DK_PRAGMA(HLS array_partition variable = v type = cyclic factor = 32 dim = 2)
#define QKV_NODEP(v) DK_PRAGMA(HLS dependence variable = v type = inter false)
#else
#define QKV_WORD_BANKS(v)
#define QKV_NODEP(v)
#endif
#if QKV_LANES > 1 && (defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_))
#define QKV_LANE_BANKS(v) DK_PRAGMA(HLS array_partition variable = v type = cyclic factor = QKV_LANES dim = 2)
#else
#define QKV_LANE_BANKS(v)
#endif
#if !defined(QKV_LANES) || W_E % QKV_LANES != 0 || HEAD_DIM % QKV_LANES != 0
#error "QKV_LANES (model/config.py) must divide W_E and HEAD_DIM"
#endif
#define HEAD_WORDS (HEAD_ROWS / W_E)  // S16 words of one KV head's rows

namespace dkq {

typedef HLS_UINT(KW + 1) kw_t;          // a beat and last (S17, S22, S31, S40)
typedef HLS_UINT(KW) beat_t;            // a beat's data
typedef HLS_UINT(32) w32_t;             // S18 ack, S28 sigma
typedef HLS_INT(8) code_t;

// The kvtab entries of one layer (3.7) and the codes of one BUILD.
struct qkv_tab {
  beat_t desc0[N_KV], desc1[N_KV], seed[N_KV];
  fb_t sigma[N_KV], inv_sigma[N_KV];
  fb_t s_k[N_KV][HEAD_DIM], inv_s_k[N_KV][HEAD_DIM];
};
struct qkv_out {
  code_t kc[N_KV][HEAD_DIM], vc[N_KV][HEAD_DIM], qc[N_KV][QN];
  HLS_UINT(16) sv[N_KV], kq[N_KV];
  HLS_INT(8) kf[N_KV];
  beat_t held[N_KV];
};
// The quantisers' state between a KV head's two passes (head_pass, head_scale): pass 1's
// scaled queries and raw values (two heads' worth: head j fills one while head j - 1's
// codes are taken from the other), the S16 reader's place, and a head's maxima and scales.
struct qkv_buf {
  fb_t qs[2][QN], vb[2][HEAD_DIM];
};
struct qkv_rd {
  len_t n;          // S16 words read so far
  bool ended, stub; // the word with last is in; that word was the stub
};
struct qkv_hd {
  fb_t aq, av;      // max |q'| and max |v| of the head (pass 1)
  fb_t kq_q, kq_v;  // 127 recip(aq), 127 recip(av) (pass 2's multipliers)
  bool zq, zv;      // aq = 0, av = 0: the codes are 0
};

// Stage:      qkv_ok
// Function:   Whether a BUILD is accepted: arg1 = QKV_ROWS and the layer below L_MAX (the
//             held beats the task keeps); any other is refused (status 7).
// Golden:     model/dk_qkv.py::qkv_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: QKV_ROWS, L_MAX
static inline bool qkv_ok(const cmd_s &c) {
  return c.arg1 == QKV_ROWS && c.layer < L_MAX;
}

// Stage:      read_kvt
// Function:   S40 to last: per KV head its entry (3.7): words 0-1 the descriptor template,
//             word 2 sigma [31:0] and inv_sigma [63:32], then s_k and inv_s_k (HEAD_DIM
//             binary32 each, 8 a word), then the held-beat seed; bad when the frame is
//             not KVT_WORDS words.
// Golden:     model/dk_qkv.py::entry_of
// Latency:    one word a cycle
// Loops:      kvt_word: II=1; kvt_parse: II=1
// Interfaces: kvtab_rd [stream]: kt;
//             entries [level]: tab;
//             framing [level]: return
// Parameters: N_KV, HEAD_DIM, KVT_WORDS
template <typename KT>
static bool read_kvt(KT &kt, qkv_tab &tab) {
  beat_t raw[KVT_WORDS];  // a plain local: a static one loses its RAM under TAPA (F23)
  len_t n = 0;
kvt_word:
  for (;;) {
    const kw_t w = kt.read();
    if (n < KVT_WORDS) raw[n] = w(KW - 1, 0);
    n++;
    if (w[KW] == 1) break;
  }
kvt_parse:
  for (len_t wi = 0; wi < KVT_WORDS; wi++) {
    const uint16_t j = wi / ENT_WORDS, k = wi % ENT_WORDS;
    const beat_t d = raw[wi];
    if (k == 0) tab.desc0[j] = d;
    else if (k == 1) tab.desc1[j] = d;
    else if (k == 2) {
      tab.sigma[j] = d(31, 0);
      tab.inv_sigma[j] = d(63, 32);
    } else if (k < 3 + 2 * SK_WORDS) {
      const uint16_t c0 = ((k - 3) % SK_WORDS) * 8;
    kvt_lane:
      for (int i = 0; i < 8; i++) {
        HLS_UNROLL();
        if (k < 3 + SK_WORDS) tab.s_k[j][c0 + i] = d(32 * i + 31, 32 * i);
        else tab.inv_s_k[j][c0 + i] = d(32 * i + 31, 32 * i);
      }
    } else {
      tab.seed[j] = d;
    }
  }
  return n != KVT_WORDS;
}

// Stage:      code8
// Function:   A symmetric int8 code: clamp(rne(v), -127, 127) (the manifest's rule).
// Golden:     model/dk_qkv.py::k_codes
// Latency:    combinational
// Interfaces: value [level]: v;
//             code [level]: return
// Parameters: none
static inline code_t code8(fb_t v) {
  const HLS_INT(12) r = rne_own(v);
  return (code_t)(r > 127 ? (HLS_INT(12))127 : r < -127 ? (HLS_INT(12))(-127) : r);
}

// Stage:      sv_code
// Function:   sv = clamp(rne(x), 1, 65535) for x = s_v * inv_sigma >= 0 (C23): exact
//             rounding half to even below 2^24, saturated above 65535.
// Golden:     model/dk_qkv.py::v_codes
// Latency:    combinational
// Interfaces: value [level]: x;
//             code [level]: return
// Parameters: none
static inline HLS_UINT(16) sv_code(fb_t x) {
  const byte_t eb = x(30, 23);
  if (x[31] || eb < 126) return 1;            // below 0.5 (or 0): rounds to 0, clamped to 1
  if (eb >= 143) return 65535;                // 2^16 and above
  const HLS_UINT(25) m = ((HLS_UINT(25))1 << 23) | (HLS_UINT(25))x(22, 0);
  const HLS_UINT(5) sh = (HLS_UINT(5))(150 - eb);  // 8 .. 24
  const HLS_UINT(25) ip = m >> sh;
  const HLS_UINT(25) fr = m & (((HLS_UINT(25))1 << sh) - 1);
  const HLS_UINT(25) half = (HLS_UINT(25))1 << (sh - 1);
  const HLS_UINT(18) r = ip + ((fr > half || (fr == half && ip[0])) ? 1 : 0);
  return r == 0 ? (HLS_UINT(16))1 : r > 65535 ? (HLS_UINT(16))65535 : (HLS_UINT(16))r;
}

// Stage:      abs_max
// Function:   The larger of two magnitudes |a|, |b| as binary32 bits (non-negative bits
//             order as their values).
// Golden:     model/dk_qkv.py::v_codes
// Latency:    combinational
// Interfaces: operands [level]: a, b;
//             larger [level]: return
// Parameters: none
static inline fb_t abs_max(fb_t a, fb_t b) {
  const fb_t x = a & ~(fb_t)F_SIGN, z = b & ~(fb_t)F_SIGN;
  return x > z ? x : z;
}

// Stage:      kappa_fix
// Function:   kappa_fixed (P5, C21: the unit's, half up): the 24-bit significand rounded
//             to 16 bits half up, kf = 142 - biased exponent, a carry to 2^16 halving q and
//             lowering kf; bad when kappa is not positive or kf falls outside 0 .. 127
//             (biased exponent 15 to 142, the kernel's dk_fp.kappa_fixed range; status 3).
// Golden:     model/dk_qkv.py::kappa_ok
// Latency:    combinational
// Interfaces: kappa [level]: x;
//             fixed [level]: kq, kf;
//             bad [level]: return
// Parameters: none
static inline bool kappa_fix(fb_t x, HLS_UINT(16) &kq, HLS_INT(8) &kf) {
  const byte_t eb = x(30, 23);
  const HLS_UINT(24) m = ((HLS_UINT(24))1 << 23) | (HLS_UINT(24))x(22, 0);
  HLS_UINT(17) q = (HLS_UINT(17))(m >> 8) + (m(7, 0) >= 128 ? 1 : 0);
  HLS_INT(10) f = (HLS_INT(10))142 - (HLS_INT(10))eb;
  if (q == 65536) {
    q = 32768;
    f = f - 1;
  }
  kq = (HLS_UINT(16))q;
  kf = (HLS_INT(8))f;
  return x[31] == 1 || eb < 15 || f < 0;  // kf outside 0 .. 127 (dk_fp.kappa_fixed's range)
}

// Stage:      head_pass
// Function:   One trip a cycle, QKV_LANES rows a trip. Pass 1 (p1) over KV head j's
//             HEAD_ROWS rows as they arrive (group order C4): a word of qkv_r read every
//             W_E / QKV_LANES trips (none once the frame's last is in: rows past it are
//             zero, the frame is short and the BUILD answers 8), its lanes taken from a
//             shift register; q' = ftz(q s_k) into qs[j % 2] with max |q'|, the key codes
//             code8(ftz(k inv_s_k)), the values into vb[j % 2] with max |v|. Pass 2 (p2),
//             beside it, the codes of head j - 1 from the other buffers: code8(ftz(q' kq_q))
//             and code8(ftz(v kq_v)), 0 where that head's maximum was 0. Every product but
//             the values' is checked for non-finite (nf), as kv_head and q_frame did
//             (k_codes and v_codes are the keys' and values' golden).
// Golden:     model/dk_qkv.py::q_codes
// Latency:    HEAD_ROWS / QKV_LANES trips with pass 1, (QN + HEAD_DIM) / QKV_LANES without
// Loops:      h_trip: II=1; h_lane, h_max: unrolled
// Interfaces: qkv_r [stream]: qkv_r;
//             entries [level]: tab;
//             head [static]: j, p1, p2, ph;
//             state [level]: b, rd, out;
//             maxima [level]: aq, av;
//             non-finite [level]: nf
// Parameters: W_E, HEAD_DIM, G_Q, QKV_LANES, DEFECT
template <typename QKV_R>
static void head_pass(QKV_R &qkv_r, const qkv_tab &tab, uint16_t j, bool p1, bool p2,
                      const qkv_hd &ph, qkv_buf &b, qkv_rd &rd, qkv_out &out, fb_t &aq,
                      fb_t &av, bool &nf) {
  const uint16_t trips = (p1 ? HEAD_ROWS : QN + HEAD_DIM) / QKV_LANES;
  const uint16_t pj = j - 1;     // pass 2's head
  const uint16_t jt = p1 ? j : (uint16_t)0;  // pass 1's head (an index in range without it)
  const uint16_t cb = j % 2, pb = pj % 2;
  vec_t sh = 0;                  // the current word, shifted down QKV_LANES lanes a trip
h_trip:
  for (uint16_t t = 0; t < trips; t++) {
    DK_PIPELINE();
    const uint16_t e = t * QKV_LANES; // the trip's first row of the head
    vec_t cur = sh >> (32 * QKV_LANES);
    if (p1 && e % W_E == 0) {
      cur = 0;
      if (!rd.ended) {
        cur = qkv_r.read();
        rd.n++;
        rd.stub = cur == stub_vec();
        rd.ended = vec_last(cur);
      }
    }
    sh = cur;
    const bool isq = e < QN, isk = !isq && e < QN + HEAD_DIM, live2 = p2 && e < QN + HEAD_DIM;
    fb_t m1 = 0;                 // the trip's max |q'| or max |v|
    bool nft = false;            // the trip's non-finite flags, ORed before the carried one
  h_lane:
    for (int l = 0; l < QKV_LANES; l++) {
      HLS_UNROLL();
      const uint16_t r = e + l, c = r % HEAD_DIM;
      const fb_t x = (fb_t)cur(32 * l + 31, 32 * l);
#if DEFECT == 5
      const fb_t sk = tab.s_k[jt][c];                        // planted: s_k for inv_s_k
#else
      const fb_t sk = isq ? tab.s_k[jt][c] : tab.inv_s_k[jt][c];
#endif
      const fb_t p = fmul_z(x, sk);
      if (p1 && isq) b.qs[cb][r] = p;
      if (p1 && isk) out.kc[jt][c] = code8(p);
      if (p1 && !isq && !isk) b.vb[cb][c] = x;
      nft = nft | (p1 && (isq || isk) && f_nf(p));
      m1 = abs_max(m1, isq ? p : x);
      const bool q2 = r < QN;    // pass 2: head pj's row r (a query) or r - QN (a value)
      const fb_t s2 = q2 ? b.qs[pb][r] : b.vb[pb][c];
      const fb_t p2v = fmul_z(s2, q2 ? ph.kq_q : ph.kq_v);
      const bool z2 = q2 ? ph.zq : ph.zv;
      const code_t cd = z2 ? (code_t)0 : code8(p2v);
      if (live2 && q2) out.qc[pj][r] = cd;
      if (live2 && !q2) out.vc[pj][c] = cd;
      nft = nft | (live2 && !z2 && f_nf(p2v));
    }
    if (p1 && isq) aq = abs_max(aq, m1);
    if (p1 && !isq && !isk) av = abs_max(av, m1);
    nf = nf | nft;
  }
}

// Stage:      head_scale
// Function:   KV head j's scales once its pass 1 is done: values a = max |v| (nf when it is
//             not finite); a = 0: zv, s_v = 1; else kq_v = ftz(127 recip(a)), s_v = ftz(a
//             f32(1/127)); sv = sv_code(ftz(s_v inv_sigma)). Queries a = max |q'|; a = 0:
//             zq, s_q = 1; else kq_q = ftz(127 recip(a)), s_q = ftz(a f32(1/127)); kappa =
//             ftz(s_q kappa_c); (kappa_q, kf) by kappa_fix. Every product checked (nf), and
//             nf when kappa is not representable (kv_head and q_frame's scalars; q_codes
//             and kappa_ok are the queries' golden).
// Golden:     model/dk_qkv.py::v_codes
// Latency:    two recip_own (25 cycles each) and the multipliers
// Interfaces: entries [level]: tab;
//             head [static]: j;
//             scales [level]: h, out;
//             non-finite [level]: nf
// Parameters: KAPPA_C_BITS
static void head_scale(const qkv_tab &tab, uint16_t j, qkv_hd &h, qkv_out &out, bool &nf) {
  bool bad = f_nf(h.av);
  h.zv = h.av == 0;
  fb_t s_v = F_ONE;
  if (!h.zv) {
    h.kq_v = fmul_z(F_127, recip_own(h.av));
    bad = bad | f_nf(h.kq_v);
    s_v = fmul_z(h.av, F_INV127);
  }
  const fb_t svv = fmul_z(s_v, tab.inv_sigma[j]);
  bad = bad | f_nf(s_v) | f_nf(svv);
  out.sv[j] = sv_code(svv);
  h.zq = h.aq == 0;
  fb_t s_q = F_ONE;
  if (!h.zq) {
    h.kq_q = fmul_z(F_127, recip_own(h.aq));
    bad = bad | f_nf(h.kq_q);
    s_q = fmul_z(h.aq, F_INV127);
  }
  const fb_t kappa = fmul_z(s_q, (fb_t)KAPPA_C_BITS);
  bad = bad | f_nf(s_q) | f_nf(kappa);
  nf = nf | bad | kappa_fix(kappa, out.kq[j], out.kf[j]);
}

// Stage:      read_rest
// Function:   S16 after the heads: the rest of the frame to its last, read and dropped;
//             bad when the frame was not QKV_ROWS / W_E words or its last word is the stub
//             (every bit 1, contract 3.9 point 9), as read_qkv's count.
// Golden:     model/dk_qkv.py::frame_read
// Latency:    one word a cycle
// Loops:      qkv_rest: II=1
// Interfaces: qkv_r [stream]: qkv_r;
//             reader [level]: rd;
//             framing [level]: return
// Parameters: W_E, QKV_ROWS
template <typename QKV_R>
static bool read_rest(QKV_R &qkv_r, qkv_rd &rd) {
qkv_rest:
  while (!rd.ended) {
    DK_PIPELINE();
    const vec_t w = qkv_r.read();
    rd.n++;
    rd.stub = w == stub_vec();
    rd.ended = vec_last(w);
  }
  return rd.n != QKV_WORDS || rd.stub;  // a count of words, not the index at last
}

// Stage:      quant_heads
// Function:   The quantisers of one BUILD as S16 arrives: head_pass with pass 1 of head j and
//             pass 2 of head j - 1 for j = 0 .. N_KV (no pass 1 at N_KV, no pass 2 at 0),
//             head_scale after each pass 1; stops at a head the frame ended before (a short
//             frame: the BUILD answers 8 and its codes are not used).
// Golden:     model/dk_qkv.py::qkv_task
// Latency:    N_KV HEAD_ROWS / QKV_LANES trips (at least the frame's arrival), then
//             (QN + HEAD_DIM) / QKV_LANES trips for the last head
// Loops:      b_head: II=none (one head a trip)
// Interfaces: qkv_r [stream]: qkv_r;
//             entries [level]: tab;
//             state [level]: b, rd, out;
//             non-finite [level]: return
// Parameters: N_KV
template <typename QKV_R>
static bool quant_heads(QKV_R &qkv_r, const qkv_tab &tab, qkv_buf &b, qkv_rd &rd,
                        qkv_out &out) {
  qkv_hd h = {0, 0, 0, 0, false, false};
  bool nf = false;
b_head:
  for (int j = 0; j <= N_KV; j++) {
    if (j < N_KV && rd.ended) break;  // the frame ended early: nothing left to quantise
    fb_t aq = 0, av = 0;
    head_pass(qkv_r, tab, (uint16_t)j, j < N_KV, j > 0, h, b, rd, out, aq, av, nf);
    if (j < N_KV) {
      h.aq = aq;
      h.av = av;
      head_scale(tab, (uint16_t)j, h, out, nf);
    }
  }
  return nf;
}

// Stage:      tok_place
// Function:   The token's tail position from the template (3.5): t = n_tail - 1 + step,
//             slot = t % PAGE_T, page_addr = (tail_base with the port tag cleared) + (t /
//             PAGE_T) RAW_PAGE; the held beat: zeros at slot 0, else the previous one (the
//             kvtab seed at step 0), with sv at u16 lane slot.
// Golden:     model/dk_qkv.py::_compute
// Latency:    combinational
// Interfaces: template [level]: d0;
//             token [level]: step, sv, prev;
//             place [level]: pa, slot, held
// Parameters: PAGE_T, RAW_PAGE
static inline void tok_place(beat_t d0, len_t step, HLS_UINT(16) sv, beat_t prev,
                             HLS_UINT(32) &pa, HLS_UINT(8) &slot, beat_t &held) {
  const HLS_UINT(32) t = (HLS_UINT(32))d0(239, 224) - 1 + step;
  slot = (HLS_UINT(8))(t % PAGE_T);
  pa = ((HLS_UINT(32))d0(191, 160) & PORT_MASK) + (t / PAGE_T) * RAW_PAGE;
  held = slot == 0 ? (beat_t)0 : prev;
  held(16 * slot + 15, 16 * slot) = sv;
}

// Stage:      write_tok
// Function:   S17 of KV head j: word 0 [31:0] page_addr, [39:32] slot, [55:40] sv,
//             [63:56] layer, [95:64] step; the key codes, the value bytes (two's
//             complement), CODE_WORDS each; the held beat with last.
// Golden:     model/dk_qkv.py::tok_words
// Latency:    2 + 2 CODE_WORDS cycles
// Loops:      tok_codes: II=1
// Interfaces: kv_tok [stream]: s;
//             fields [level]: pa, slot, sv, layer, step, kc, vc, held
// Parameters: HEAD_DIM, CODE_WORDS, DEFECT
template <typename S>
static void write_tok(S &s, HLS_UINT(32) pa, HLS_UINT(8) slot, HLS_UINT(16) sv, byte_t layer,
                      len_t step, const code_t kc[HEAD_DIM], const code_t vc[HEAD_DIM],
                      beat_t held) {
  kw_t w0 = 0;
  w0(31, 0) = pa;
  w0(39, 32) = slot;
  w0(55, 40) = sv;
  w0(63, 56) = layer;
  w0(95, 64) = step;
  s.write(w0);
tok_codes:
  for (int k = 0; k < 2 * CODE_WORDS; k++) {
    DK_PIPELINE();
    kw_t w = 0;
  tok_byte:
    for (int i = 0; i < 32; i++) {
      HLS_UNROLL();
      const uint16_t c = (k % CODE_WORDS) * 32 + i;
#if DEFECT == 1
      const code_t v = vc[c];                               // planted: values sign-magnitude
      const HLS_UINT(8) vb = v < 0 ? (HLS_UINT(8))(0x80 | (HLS_UINT(8))(-v)) : (HLS_UINT(8))v;
#else
      const HLS_UINT(8) vb = (HLS_UINT(8))vc[c];
#endif
      if (c < HEAD_DIM) w(8 * i + 7, 8 * i) = k < CODE_WORDS ? (HLS_UINT(8))kc[c] : vb;
    }
    s.write(w);
  }
  kw_t h = held;
  h[KW] = 1;
  s.write(h);
}

// Stage:      write_frame
// Function:   S22 frame j: the template with n_tail + step, kappa_q, kf and g = G_Q (3.5
//             "Frames"), then the QN query codes from byte 64 (code (g, c) at byte g
//             HEAD_DIM + c), padded to a beat; last on the final beat. With probe the same
//             codes on S31 (pr_q), 32 a word, last.
// Golden:     model/dk_qkv.py::frame_words
// Latency:    2 + Q_BEATS cycles
// Loops:      q_beat: II=1
// Interfaces: frame [stream]: f;
//             pr_q [stream]: pq;
//             fields [level]: d0, d1, step, kq, kf, qc, probe
// Parameters: G_Q, HEAD_DIM, Q_BEATS, DEFECT
template <typename FR, typename PQ>
static void write_frame(FR &f, PQ &pq, beat_t d0, beat_t d1, len_t step, HLS_UINT(16) kq,
                        HLS_INT(8) kf, const code_t qc[QN], bool probe) {
  kw_t a = d0, b = d1;
#if DEFECT == 4
  a(239, 224) = d0(239, 224);                               // planted: n_tail not advanced
#else
  a(239, 224) = (HLS_UINT(16))(d0(239, 224) + step);
#endif
  a(255, 240) = kq;
  b(7, 0) = (HLS_UINT(8))kf;
  b(15, 8) = G_Q;
  f.write(a);
  f.write(b);
q_beat:
  for (int k = 0; k < Q_BEATS; k++) {
    DK_PIPELINE();
    kw_t w = 0;
  q_byte:
    for (int i = 0; i < 32; i++) {
      HLS_UNROLL();
      const uint16_t c = k * 32 + i;
      if (c < QN) w(8 * i + 7, 8 * i) = (HLS_UINT(8))qc[c];
    }
    w[KW] = k == Q_BEATS - 1;
    f.write(w);
    if (probe) pq.write(w);
  }
}

// Stage:      take_ack
// Function:   KV head j's acknowledgement (S18) after the token writes: a loop that waits
//             while the stream is empty, then the read. A blocking read of S18 alone has no
//             dependence on the S17 writes before it, and Vitis HLS hoisted it into
//             build_job's second state, ahead of every token write; kv_app answers only a
//             token it has, so the kernel stopped (the kernel's RTL co-simulation at toy-D,
//             2026-11-28). A loop is an FSM region of its own, entered only after the
//             regions before it, so the read follows the writes as in the source.
// Golden:     model/dk_qkv.py::qkv_task
// Latency:    one cycle a check while empty, then the read
// Loops:      ack_poll: II=1
// Interfaces: kv_ack [stream]: a;
//             word [level]: return
// Parameters: none
template <typename ACK>
static w32_t take_ack(ACK &a) {
ack_poll:
  while (a.empty()) {
  }
  return a.read();
}

// Stage:      build_job
// Function:   One BUILD (contract 3.9 and dk_graph.plan): S40 read whole, then S16 read
//             while it is quantised (quant_heads: a head's codes as its rows arrive; skipped
//             for a void, refused or misframed command), then S16 to its last; the
//             status (void: 0; a refused count 7; a misframed or stub input, or the held
//             state invalid at a step after 0: 8; a non-finite result 3) fixed before the
//             first output; S17 for every KV head (a one-word stub when the command does
//             no work); then the N_KV acknowledgements, each polled after every token
//             write (take_ack: a blocking read was scheduled ahead of them); then per head j the frame on frame[j %
//             E], sigma on asig and (probe) the codes on pr_q, stubs when the command does
//             no work or an acknowledgement carried a status. The held beats change on a
//             clean BUILD only (invalid after a refused or void one, or a failed append).
// Golden:     model/dk_qkv.py::qkv_task
// Latency:    the inputs' words, the quantisers, then the outputs' words
// Loops:      b_inval: II=1; b_tok, b_ack, b_frame:
//             unrolled (constant indices into the stream arrays)
// Interfaces: streams [stream]: qkv_r, kt, kv_tok, kv_ack, frame, asig, pr_q;
//             command [level]: c;
//             state [level]: held, valid;
//             status [level]: return
// Parameters: N_KV, N_ENG, L_MAX, QKV_ROWS, DEFECT
template <typename QKV_R, typename KT, typename TOK, typename ACK, typename FR, typename SIG,
          typename PQ>
static byte_t build_job(const cmd_s &c, QKV_R &qkv_r, KT &kt, TOK kv_tok[N_KV],
                        ACK kv_ack[N_KV], FR frame[N_ENG], SIG &asig, PQ &pr_q,
                        beat_t held[L_MAX][N_KV], bool valid[L_MAX][N_KV]) {
  qkv_tab tab;        // plain locals, not static: under TAPA a static array of a template
  qkv_out out;        // stage gets a module name of 259 characters and Vitis writes no
  qkv_buf b;          // file for it (dk-seq a framework limitation noted by the study)
  QKV_WORD_BANKS(out.kc);
  QKV_WORD_BANKS(out.vc);
  QKV_WORD_BANKS(out.qc);
  QKV_LANE_BANKS(b.qs);
  QKV_LANE_BANKS(b.vb);
  QKV_NODEP(b.qs);    // pass 1 writes one head's buffer, pass 2 reads the other (head_pass)
  QKV_NODEP(b.vb);
  const bool vd = (c.flags & FLAG_VOID) != 0, probe = (c.flags & FLAG_PROBE) != 0;
  const bool ft = read_kvt(kt, tab);  // S40 first: pass 1 needs s_k (3.9 point 10)
  const uint16_t l = c.layer < L_MAX ? (uint16_t)c.layer : (uint16_t)0;
  bool inval = false;
b_inval:
  for (int j = 0; j < N_KV; j++) inval = inval || !valid[l][j];
  const bool held_bad = c.step != 0 && inval;
  qkv_rd rd = {0, false, false};
  bool nf = false;
  if (!vd && qkv_ok(c) && !ft && !held_bad) nf = quant_heads(qkv_r, tab, b, rd, out);
  const bool fq = read_rest(qkv_r, rd);  // S16 to its last, whatever was quantised
  byte_t st = ST_OK;
  if (!vd) {
    if (!qkv_ok(c)) st = ST_REFUSED;
    else if (fq || ft || held_bad) st = ST_FRAME;
    else if (nf) st = ST_NONFINITE;
  }
  const bool quiet = vd || st != ST_OK;
  HLS_UINT(32) pa[N_KV];
  HLS_UINT(8) slot[N_KV];
b_tok:
  for (int j = 0; j < N_KV; j++) {
    HLS_UNROLL();  // constant indices into the stream arrays
    if (quiet) {
      kv_tok[j].write((kw_t)1 << KW);
      continue;
    }
#if DEFECT == 2
    const beat_t prev = c.step == 0 ? (beat_t)0 : held[l][j];  // planted: seed not used
#else
    const beat_t prev = c.step == 0 ? tab.seed[j] : held[l][j];
#endif
    tok_place(tab.desc0[j], c.step, out.sv[j], prev, pa[j], slot[j], out.held[j]);
    write_tok(kv_tok[j], pa[j], slot[j], out.sv[j], c.layer, c.step, out.kc[j], out.vc[j],
              out.held[j]);
  }
  bool ack_bad = false;
b_ack:
  for (int j = 0; j < N_KV; j++) {
    HLS_UNROLL();  // constant indices into the stream arrays
    const w32_t a = take_ack(kv_ack[j]);  // after the token writes (take_ack)
#if DEFECT == 3
    const bool bad = false;                                // planted: ack status ignored
#else
    const bool bad = a(7, 0) != 0;
#endif
    ack_bad = ack_bad || bad;
    if (!quiet) held[l][j] = out.held[j];
    valid[l][j] = !quiet && !bad;
  }
b_frame:
  for (int j = 0; j < N_KV; j++) {
    HLS_UNROLL();  // constant indices into the stream arrays
    if (quiet || ack_bad) {
      frame[j % N_ENG].write((kw_t)1 << KW);
      asig.write((w32_t)SV_STUB);
      if (probe) pr_q.write((kw_t)1 << KW);
    } else {
      write_frame(frame[j % N_ENG], pr_q, tab.desc0[j], tab.desc1[j], c.step, out.kq[j],
                  out.kf[j], out.qc[j], probe);
      asig.write((w32_t)tab.sigma[j]);
    }
  }
  return st;
}

// Stage:      qkv_task
// Function:   One call: commands until END; BUILD (1) by build_job; DRAIN (2), arg1 n:
//             n stub frames on every engine's stream, round by round: frame k to every
//             engine in turn, then k + 1, the order d_anorm reads them in (status 1's
//             drain, kernel contract 3.9 point 6 as revised 2026-11-28; engine by engine,
//             the bounded FIFOs closed a cycle at l1b); an opcode the task does not have reads and writes nothing and
//             answers 7; END answers one token with the commands run. The held beats are
//             invalid after reset (3.9 point 4).
// Golden:     model/dk_qkv.py::qkv_task
// Latency:    the commands' jobs
// Loops:      cmd_loop: (one command a trip); drain_e: unrolled; drain_n: II=1; v_reset,
//             v_reset_j: II=1
// Interfaces: commands [stream]: cmd;
//             done tokens [stream]: done;
//             streams [stream]: qkv_r, kt, kv_tok, kv_ack, frame, asig, pr_q
// Parameters: N_KV, N_ENG, L_MAX
template <typename CMD, typename DONE, typename QKV_R, typename KT, typename TOK, typename ACK,
          typename FR, typename SIG, typename PQ>
static void qkv_task(CMD &cmd, DONE &done, QKV_R &qkv_r, KT &kt, TOK kv_tok[N_KV],
                     ACK kv_ack[N_KV], FR frame[N_ENG], SIG &asig, PQ &pr_q) {
  beat_t held[L_MAX][N_KV];  // a plain local: it lives for the call (commands until END)
  bool valid[L_MAX][N_KV];
v_reset:
  for (int l = 0; l < L_MAX; l++)
  v_reset_j:
    for (int j = 0; j < N_KV; j++) valid[l][j] = false;
  HLS_UINT(64) n = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      cmd_s e = c;
      e.phase = PH_END;
      e.layer = 0;
      done.write(done_word(e, UNIT_QKV, ST_OK, n));
      return;
    }
    n++;
    byte_t st = ST_REFUSED;
    if (c.opcode == OP_DRAIN) {
    drain_n:
      for (len_t k = 0; k < c.arg1; k++) {  // round by round (contract 3.9 point 6)
      drain_e:
        for (int e = 0; e < N_ENG; e++) {
          HLS_UNROLL();
          frame[e].write((kw_t)1 << KW);
        }
      }
      st = ST_OK;
    } else if (c.opcode == OP_BUILD) {
      st = build_job(c, qkv_r, kt, kv_tok, kv_ack, frame, asig, pr_q, held, valid);
    }
    done.write(done_word(c, UNIT_QKV, st, 0));
  }
}
}  // namespace dkq
#endif
