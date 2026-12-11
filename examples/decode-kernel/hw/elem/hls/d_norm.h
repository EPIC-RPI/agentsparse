// d_norm: RMSNorm of the block state with the gain row (kernel contract 1.2, 6.1 rmsnorm,
// sum_sq; emulator DkEmulator.rmsnorm). Stages of the task, in the order they run.
#ifndef D_NORM_H
#define D_NORM_H
#include "dk_own.h"

#define UNIT_NORM 3
#define OP_NORM 1
#define NPART 16  // sum_sq's partial sums (contract 6.1): element c goes to partial c % 16
#define NM_LC (W_E / NORM_SHARE)  // pass 1 lanes a cycle when NORM_SHARE is above 1
#if NORM_SHARE != 1 && (W_E != NPART || NM_LC < 1 || NM_LC * NORM_SHARE != W_E || NORM_SHARE < 8)
#error "NORM_SHARE is 1, or 8 or 16 at W_E = 16 (the adder's recurrence needs 8 trips)"
#endif

// Stage:      norm_ok
// Function:   Whether d_norm accepts a command: NORM with n (arg1) a power of two in
//             [16, D_MAX]; any other is refused (status 7).
// Golden:     model/dk_elem.py::norm_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: D_MAX
static inline bool norm_ok(const cmd_s &c) {
  const len_t n = c.arg1;
  return c.opcode == OP_NORM && n >= 16 && n <= D_MAX && (n & (n - 1)) == 0;
}

// Stage:      norm_sumsq
// Function:   Pass 1: reads h to its word with last, keeps the count's n elements in buf,
//             and accumulates p[i] = ftz(p[i] + ftz(x[c] * x[c])) over c = i, i + 16, ...
//             sequentially in c (contract 6.1 sum_sq). One trip takes 16 elements
//             (16 / W_E words), so each partial is updated once a trip: the trip
//             interval is the adder's latency or 16 / W_E, whichever is larger. After an
//             early last a trip reads no more; past the count the rest is drained; frame
//             when last is not on word n / W_E - 1 or the last word is the stub word. A
//             non-finite square or partial carries into the sum (tested in norm_factor).
// Golden:     model/dkv_emu.py::sum_sq
// Latency:    n / 16 trips at the achieved II plus the adder and multiplier depth
//             Built at NORM_SHARE 1; above it norm_sumsq_sh takes its place.
// Loops:      sumsq_grp: II=6 (the recurrence through each partial's adder: fadd_own is six
//             stages at 300 MHz; measured, csynth)
// Interfaces: h [stream]: h;
//             vector store [memory]: buf;
//             count [static]: n;
//             partials [level]: p;
//             framing [level]: frame
// Parameters: W_E, D_MAX
template <typename H>
static void norm_sumsq(H &h, fb_t buf[D_MAX], len_t n, fb_t p[NPART],
                       bool &frame) {
  for (int i = 0; i < NPART; i++) {
    HLS_UNROLL();
    p[i] = 0;
  }
  const len_t words = n / W_E;
  bool ended = false, mk = false;
  len_t at = 0;
sumsq_grp:
  for (len_t g = 0; g < n / NPART; g++) {
    DK_PIPELINE_REC();
    for (int k = 0; k < NPART / W_E; k++) {
      HLS_UNROLL();
      const len_t wi = g * (NPART / W_E) + k;
      if (!ended) {
        const vec_t w = h.read();
        ended = vec_last(w);
        mk = vec_stub(w);
        at = wi;
        for (int l = 0; l < W_E; l++) {
          HLS_UNROLL();
          const fb_t x = lane_get(w, l);
          buf[wi * W_E + l] = x;
          p[k * W_E + l] = fadd_z(p[k * W_E + l], fmul_z(x, x));
        }
      }
    }
    if (ended) break;
  }
  if (!ended) {  // the count's words came without last: drop the rest of the frame
    drain_vec(h);
    at = words;
  }
  frame = frame_bad(at, words) || mk;
}

// Stage:      norm_sumsq_sh
// Function:   norm_sumsq with shared operators (NORM_SHARE 8 or 16): the same partial sums
//             p[i] = ftz(p[i] + ftz(x[c] * x[c])) in the same order, W_E / NORM_SHARE lanes
//             a trip, NORM_SHARE trips a word. Partial k NM_LC + l lives in pa[l][k] and
//             is read again exactly NORM_SHARE trips after it is written, which is the
//             time its add needs: two adders and two multipliers (one each at 16) at a
//             trip a cycle do what sixteen of each did at one trip in six cycles. The
//             word is stored whole at its first trip; words past the count are read and
//             dropped; frame as norm_sumsq.
// Golden:     model/dkv_emu.py::sum_sq
// Latency:    NORM_SHARE n / W_E cycles plus the adder and multiplier depth
// Loops:      sumsq_grp: II=1; sumsq_out: II=1
// Interfaces: h [stream]: h;
//             vector store [memory]: buf;
//             count [static]: n;
//             partials [level]: p;
//             framing [level]: frame
// Parameters: W_E, D_MAX, NORM_SHARE
template <typename H>
static void norm_sumsq_sh(H &h, fb_t buf[D_MAX], len_t n, fb_t p[NPART],
                          bool &frame) {
#if NORM_SHARE > 1
  fb_t pa[NM_LC][NORM_SHARE];
  DK_ROWS(pa);
  const len_t words = n / W_E;
  bool ended = false, mk = false;
  len_t at = 0, wi = 0;
  HLS_UINT(5) k = 0;
  HLS_UINT(VEC_W) held = 0;
sumsq_grp:
  for (;;) {
    DK_PIPELINE();
    DK_DEPN(pa, NORM_SHARE);
    if (k == 0) {  // a word's first trip: read it, store it
      const vec_t w = h.read();
      ended = vec_last(w);
      mk = vec_stub(w);
      at = wi;
      held = w(VEC_W - 1, 0);
      if (wi < words) {
        for (int l = 0; l < W_E; l++) {
          HLS_UNROLL();
          buf[wi * W_E + l] = lane_get(w, l);
        }
      }
    }
    const bool live = wi < words;
    const bool wend = !live || k == NORM_SHARE - 1;  // the word's last trip
    if (live) {
      for (int l = 0; l < NM_LC; l++) {
        HLS_UNROLL();
        const fb_t x = held(32 * l + 31, 32 * l);
        const fb_t was = wi == 0 ? (fb_t)0 : pa[l][k];
        pa[l][k] = fadd_z(was, fmul_z(x, x));
      }
      held = held >> (32 * NM_LC);
    }
    if (wend && ended) break;
    wi = wend ? (len_t)(wi + 1) : wi;
    k = wend ? (HLS_UINT(5))0 : (HLS_UINT(5))(k + 1);
  }
sumsq_out:
  for (int q = 0; q < NORM_SHARE; q++) {
    DK_PIPELINE();
    for (int l = 0; l < NM_LC; l++) {
      HLS_UNROLL();
      p[q * NM_LC + l] = pa[l][q];
    }
  }
  frame = frame_bad(at, words) || mk;
#endif
}

// Stage:      norm_tree
// Function:   S = T(p0..p7) + T(p8..p15), T(a..h) = ((a + b) + (c + d)) + ((e + f) +
//             (g + h)): the pairwise tree of contract 6.1 (revised R1b), each add
//             flushed. DEFECT = 1 plants the order the contract warns against (halves
//             folded first: p[i] + p[i + 8], then the tree).
// Golden:     model/dkv_emu.py::sum_sq
// Latency:    four adder depths
// Interfaces: partials [level]: p;
//             sum [level]: return
// Parameters: DEFECT
static fb_t norm_tree(const fb_t p[NPART]) {
  fb_t a[8], b[4];
  for (int i = 0; i < 8; i++) {
    HLS_UNROLL();
#if DEFECT == 1
    a[i] = fadd_z(p[i], p[i + 8]);
#else
    a[i] = fadd_z(p[2 * i], p[2 * i + 1]);
#endif
  }
  for (int i = 0; i < 4; i++) {
    HLS_UNROLL();
    b[i] = fadd_z(a[2 * i], a[2 * i + 1]);
  }
  return fadd_z(fadd_z(b[0], b[1]), fadd_z(b[2], b[3]));
}

// Stage:      norm_factor
// Function:   r = rsqrt(ms + f32(RMS_EPS)) with ms = S * f32(1/n), 1/n a power of two
//             written as bits (exact, as the emulator's f32(1/D_MODEL)); bad when
//             ms + eps is non-finite (a non-finite square, partial or sum got there).
// Golden:     model/dk_elem.py::rmsnorm
// Latency:    a multiplier, an adder and rsqrt_own (about 90 cycles)
// Interfaces: sum [level]: s;
//             count [static]: n;
//             non-finite [level]: bad;
//             factor [level]: return
// Parameters: RMS_EPS_BITS
static fb_t norm_factor(fb_t s, len_t n, bool &bad) {
  const byte_t lg = (byte_t)(31 - n.countLeadingZeros());
  const fb_t inv_n = (fb_t)(127 - lg) << 23;
  const fb_t arg = fadd_z(fmul_z(s, inv_n), (fb_t)RMS_EPS_BITS);
  bad = f_nf(arg);
  return rsqrt_own(arg);
}

// Stage:      norm_scale
// Function:   Pass 2: y = ftz(ftz(x * r) * g) per element, x from buf, g from the gain
//             stream read to last, written to nq W_E lanes a word, last on the count's
//             final word. nq ends with the stub word when the status is not 0: at the
//             gain word that carries an early last, else in place of the final word (gain
//             without last there, or its last word the stub word: frame; a non-finite y:
//             bad); words past the count are dropped. With skip (h a stub input, or a
//             non-finite factor: known before any output) gain is read to last and
//             judged, and nq is the one-word stub.
// Golden:     model/dk_elem.py::rmsnorm
// Latency:    n / W_E cycles plus two multiplier depths
// Loops:      scale_word: II=1
// Interfaces: gain [stream]: gain;
//             nq [stream]: nq;
//             vector store [memory]: buf;
//             settings [static]: n, r, skip;
//             flags [level]: bad, frame
// Parameters: W_E, D_MAX
template <typename GAIN, typename NQ>
static void norm_scale(GAIN &gain, NQ &nq,
                       const fb_t buf[D_MAX], len_t n, fb_t r, bool skip, bool &bad,
                       bool &frame) {
  const len_t words = n / W_E;
  if (skip) {
    const bool gb = drain_chk(gain, words);
    nq.write(stub_vec());
    frame = frame | gb;
    return;
  }
  bool nf = false, mk = false;
  len_t at = 0;
scale_word:
  for (len_t wi = 0;; wi++) {
    DK_PIPELINE();
    const vec_t g = gain.read();
    const bool last = vec_last(g);
    if (wi < words) {
      vec_t y = 0;
      bool nfw = false;
      for (int l = 0; l < W_E; l++) {
        HLS_UNROLL();
        const fb_t v = fmul_z(fmul_z(buf[wi * W_E + l], r), lane_get(g, l));
        nfw = nfw | f_nf(v);
        y(32 * l + 31, 32 * l) = v;
      }
      nf = nf | nfw;
      const bool fin = wi == words - 1;
      y[VEC_W] = fin;
      const bool st = fin ? (!last || vec_stub(g) || nf) : last;
      nq.write(st ? stub_vec() : y);
    }
    if (last) {
      at = wi;
      mk = vec_stub(g);
      break;
    }
  }
  bad = bad | nf;
  frame = frame | frame_bad(at, words) | mk;
}

// Stage:      norm_task
// Function:   The task: one command at a time until END; NORM runs the two passes and
//             answers with its status (0, 3 non-finite, 8 framing); a refused NORM reads
//             h and gain to last and writes a stub nq (7); another opcode reads and writes
//             nothing (7); END answers with the number of commands before it.
// Golden:     model/dk_elem.py::norm_task
// Latency:    per NORM: 2 n / W_E plus about 130 cycles at W_E = 16 (II of sumsq_grp)
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             h [stream]: h;
//             gain [stream]: gain;
//             nq [stream]: nq
// Parameters: D_MAX
template <typename CMD, typename DONE, typename H, typename GAIN, typename NQ>
static void norm_task(CMD &cmd, DONE &done,
                      H &h, GAIN &gain,
                      NQ &nq) {
  fb_t buf[D_MAX];
  DK_BANK(buf);
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_NORM, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (norm_ok(c) && !vd) {
      bool bad = false, frame = false;
      fb_t p[NPART];
#if NORM_SHARE == 1
      norm_sumsq(h, buf, c.arg1, p, frame);
#else
      norm_sumsq_sh(h, buf, c.arg1, p, frame);
#endif
      const fb_t r = norm_factor(norm_tree(p), c.arg1, bad);
      norm_scale(gain, nq, buf, c.arg1, r, frame || bad, bad, frame);
      st = status_of(frame, bad);
    } else if (c.opcode == OP_NORM) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      drain_vec(h);
      drain_vec(gain);
      nq.write(stub_vec());
    }
    done.write(done_word(c, UNIT_NORM, st, 0));
  }
}
#endif
