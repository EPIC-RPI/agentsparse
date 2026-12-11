// d_argmax: the token and the runner-up of the logits (kernel contract 1.2, C30, C16, S32;
// emulator argmax_c30; the runner-up is this study's definition, model/dk_elem.py).
#ifndef D_ARGMAX_H
#define D_ARGMAX_H
#include "dk_fp.h"

#define UNIT_ARGMAX 16
#define OP_ARGMAX 1
#define AM_LEN_MAX (1u << 24)
#define AM_NONE 0xFFFFFFFFu  // the id of an empty candidate (its key 0 loses to every value)

struct am_top {
  fb_t k1, i1, k2, i2;  // best and runner-up: key (f_key) and id
};

// Stage:      argmax_ok
// Function:   Whether d_argmax accepts a command: ARGMAX with n (arg1) in [2, 2^24].
// Golden:     model/dk_elem.py::argmax_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: none
static inline bool argmax_ok(const cmd_s &c) {
  return c.opcode == OP_ARGMAX && c.arg1 >= 2 && c.arg1 <= AM_LEN_MAX;
}

// Stage:      am_better
// Function:   Whether candidate (ka, ia) ranks above (kb, ib): a larger key, or an equal
//             key and a lower id (C30).
// Golden:     model/dk_elem.py::runner_up
// Latency:    combinational
// Interfaces: candidates [level]: ka, ia, kb, ib;
//             above [level]: return
// Parameters: none
static inline bool am_better(fb_t ka, fb_t ia, fb_t kb, fb_t ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// Stage:      am_insert
// Function:   One candidate into a best-two list.
// Golden:     model/dk_elem.py::runner_up
// Latency:    combinational
// Interfaces: list [level]: t;
//             candidate [level]: k, i
// Parameters: none
static inline void am_insert(am_top &t, fb_t k, fb_t i) {
  if (am_better(k, i, t.k1, t.i1)) {
    t.k2 = t.k1;
    t.i2 = t.i1;
    t.k1 = k;
    t.i1 = i;
  } else if (am_better(k, i, t.k2, t.i2)) {
    t.k2 = k;
    t.i2 = i;
  }
}

// Stage:      am_place
// Function:   am_insert with its two comparisons made beforehand (b1: the candidate ranks
//             above the best, b2: above the runner-up): the same list.
// Golden:     model/dk_elem.py::runner_up
// Latency:    combinational
// Interfaces: list [level]: t;
//             candidate [level]: k, i, b1, b2
// Parameters: none
static inline void am_place(am_top &t, fb_t k, fb_t i, bool b1, bool b2) {
  if (b1) {
    t.k2 = t.k1;
    t.i2 = t.i1;
    t.k1 = k;
    t.i1 = i;
  } else if (b2) {
    t.k2 = k;
    t.i2 = i;
  }
}

// Stage:      argmax_scan
// Function:   y_logit to its word with last, its first n lanes the logits (lanes past n,
//             the padding and any words past the count, ignored): each lane keeps
//             its best two (ids in a lane rise, so a strict key compare keeps the lower id
//             on ties); then the lanes merged in lane order, one lane a trip. bad on a NaN
//             (C30), ORed over a word's lanes first: a conditional OR a lane chained the
//             16 lanes into the loop's carried flag (csynth: 8.1 ns at W_E = 16). The merge
//             takes three trips a candidate, each result registered: fetch it from its lane,
//             compare it with both entries of the list, place it (am_place); in one trip the
//             compare, select and next compare were the kernel's worst routed path (a project note,
//             8 levels with fanout-128 select nets, -0.320 ns). Frame
//             when last is not on word ceil(n / W_E) - 1 or the last word is the stub word.
// Golden:     model/dk_elem.py::runner_up
// Latency:    ceil(n / W_E) cycles plus the lane merge (6 (W_E - 1) trips)
// Loops:      scan_word: II=1; am_merge: II=1
// Interfaces: y_logit [stream]: y_logit;
//             count [static]: n;
//             result [level]: top;
//             flags [level]: bad, frame
// Parameters: W_E
template <typename Y_LOGIT>
static void argmax_scan(Y_LOGIT &y_logit, len_t n, am_top &top, bool &bad,
                        bool &frame) {
  const len_t words = (n + W_E - 1) / W_E;
  am_top lane[W_E];
  for (int l = 0; l < W_E; l++) {
    HLS_UNROLL();
    lane[l].k1 = lane[l].k2 = 0;
    lane[l].i1 = lane[l].i2 = AM_NONE;
  }
  bool nan = false, mk = false;
  len_t at = 0;
scan_word:
  for (len_t wi = 0;; wi++) {
    DK_PIPELINE();
    const vec_t w = y_logit.read();
    bool nanw = false;  // the word's NaN flag, an OR of the lanes, then one carried OR
    for (int l = 0; l < W_E; l++) {
      HLS_UNROLL();
      const fb_t id = wi * W_E + l;
      const fb_t x = lane_get(w, l);
      const bool live = id < n;
      nanw = nanw | (live && f_isnan(x));
      if (live) am_insert(lane[l], f_key(x), id);
    }
    nan = nan | nanw;
    if (vec_last(w)) {
      at = wi;
      mk = vec_stub(w);
      break;
    }
  }
  top = lane[0];
  fb_t ck = 0, ci = 0;          // the candidate, fetched (phase 0)
  bool b1 = false, b2 = false;  // it ranks above top's best / runner-up (phase 1)
  HLS_UINT(2) ph = 0;           // the trip's phase
  HLS_UINT(5) cn = 0;           // the candidate: lane cn / 2 + 1, its best (even) or runner-up
am_merge:
  for (int t = 0; t < 6 * (W_E - 1); t++) {  // three trips a candidate, every result registered
    DK_PIPELINE();
    if (ph == 0) {
      const am_top ln = lane[cn / 2 + 1];
      ck = cn[0] ? ln.k2 : ln.k1;
      ci = cn[0] ? ln.i2 : ln.i1;
    } else if (ph == 1) {
      b1 = am_better(ck, ci, top.k1, top.i1);
      b2 = am_better(ck, ci, top.k2, top.i2);
    } else {
      am_place(top, ck, ci, b1, b2);
      cn = cn + 1;
    }
    ph = ph == 2 ? (HLS_UINT(2))0 : (HLS_UINT(2))(ph + 1);
  }
  bad = nan;
  frame = frame_bad(at, words) || mk;
}

// Stage:      argmax_task
// Function:   The task: one command at a time until END; ARGMAX writes the S32 word
//             ([31:0] token, [63:32] top1, [95:64] id1, [127:96] top2, [159:128] id2,
//             the values as their bits) to pr_tok and answers with the token as value
//             (C16); a stub input (8) and a NaN logit (3) give the stub word (bit 255)
//             and token 0; a refused ARGMAX reads its frame to last and writes
//             the stub (7); another opcode reads and writes nothing (7); END with the
//             commands before it.
// Golden:     model/dk_elem.py::argmax_task
// Latency:    per ARGMAX: ceil(n / W_E) cycles plus about 6 W_E
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             y_logit [stream]: y_logit;
//             pr_tok [stream]: pr_tok
// Parameters: none
template <typename CMD, typename DONE, typename Y_LOGIT, typename PR_TOK>
static void argmax_task(CMD &cmd, DONE &done,
                        Y_LOGIT &y_logit, PR_TOK &pr_tok) {
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_ARGMAX, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    HLS_UINT(64) token = 0;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (argmax_ok(c) && !vd) {
      bool bad = false, frame = false;
      am_top t;
      argmax_scan(y_logit, c.arg1, t, bad, frame);
      tok_t w = 0;
      w(31, 0) = t.i1;
      w(63, 32) = key_bits(t.k1);
      w(95, 64) = t.i1;
      w(127, 96) = key_bits(t.k2);
      w(159, 128) = t.i2;
      const bool sb = frame || bad;  // any status but 0: the stub word, token 0
      pr_tok.write(sb ? (tok_t)1 << 255 : w);
      token = sb ? (fb_t)0 : t.i1;
      st = status_of(frame, bad);
    } else if (c.opcode == OP_ARGMAX) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      drain_vec(y_logit);
      pr_tok.write((tok_t)1 << 255);
    }
    done.write(done_word(c, UNIT_ARGMAX, st, token));
  }
}
#endif
