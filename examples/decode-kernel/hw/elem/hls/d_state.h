// d_state: the block state h, its load, emit and the residual add (kernel contract 1.2,
// 6.1 add; emulator DkEmulator.add).
#ifndef D_STATE_H
#define D_STATE_H
#include "dk_fp.h"

#define UNIT_STATE 2
#define OP_LOAD 1
#define OP_EMIT 2
#define OP_ADD 3
#define ST_LC (W_E / STATE_SHARE)  // lanes a cycle in ADD: STATE_SHARE words' worth share an adder
#if ST_LC < 1 || ST_LC * STATE_SHARE != W_E
#error "STATE_SHARE divides W_E"
#endif

// Stage:      state_ok
// Function:   Whether d_state accepts a command: LOAD, EMIT or ADD with n (arg1) a
//             multiple of 16 in [16, D_MAX]; any other is refused (status 7).
// Golden:     model/dk_elem.py::state_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: D_MAX
static inline bool state_ok(const cmd_s &c) {
  return c.opcode >= OP_LOAD && c.opcode <= OP_ADD && (c.arg1 & 15) == 0 && c.arg1 >= 16 &&
         c.arg1 <= D_MAX;
}

// Stage:      state_load
// Function:   LOAD: emb_h to its word with last, the count's n / W_E words into ram;
//             frame when last is not on word n / W_E - 1 or the last word is the stub word.
// Golden:     model/dk_elem.py::state_task
// Latency:    n / W_E cycles plus a few
// Loops:      load_h: II=1
// Interfaces: emb_h [stream]: emb_h;
//             state [memory]: ram;
//             count [static]: n;
//             framing [level]: frame
// Parameters: W_E, D_MAX
template <typename EMB_H>
static void state_load(EMB_H &emb_h, fb_t ram[D_MAX], len_t n, bool &frame) {
  const len_t words = n / W_E;
  len_t at = 0;
  bool mk = false;
load_h:
  for (len_t wi = 0;; wi++) {
    DK_PIPELINE();
    const vec_t w = emb_h.read();
    if (wi < words) {
      for (int l = 0; l < W_E; l++) {
        HLS_UNROLL();
        ram[wi * W_E + l] = lane_get(w, l);
      }
    }
    if (vec_last(w)) {
      at = wi;
      mk = vec_stub(w);
      break;
    }
  }
  frame = frame_bad(at, words) || mk;
}

// Stage:      state_emit
// Function:   EMIT: the first n elements of ram to h (and to pr_h with PROBE), W_E lanes
//             a word, last on the final word.
// Golden:     model/dk_elem.py::state_task
// Latency:    n / W_E cycles plus a few
// Loops:      emit_h: II=1
// Interfaces: h [stream]: h;
//             pr_h [stream]: pr_h;
//             state [memory]: ram;
//             count and probe [static]: n, probe
// Parameters: W_E, D_MAX
template <typename H, typename PR_H>
static void state_emit(H &h, PR_H &pr_h, const fb_t ram[D_MAX],
                       len_t n, bool probe) {
  const len_t words = n / W_E;
emit_h:
  for (len_t wi = 0; wi < words; wi++) {
    DK_PIPELINE();
    vec_t w = 0;
    for (int l = 0; l < W_E; l++) {
      HLS_UNROLL();
      w(32 * l + 31, 32 * l) = ram[wi * W_E + l];
    }
    w[VEC_W] = wi == words - 1;
    h.write(w);
    if (probe) pr_h.write(w);
  }
}

// Stage:      state_add
// Function:   ADD, the residual add: ram[i] = ftz(ram[i] + y[i]) for the count's n
//             elements of y_res, read to its word with last (contract 6.1 add), ST_LC
//             lanes a trip (STATE_SHARE trips a word: that many words' worth of lanes
//             share an adder; y_res arrives a word per 25 cycles in the kernel); frame
//             when last is not on word n / W_E - 1 or the last word is the stub word; bad
//             when a sum is non-finite.
// Golden:     model/dk_elem.py::add
// Latency:    STATE_SHARE n / W_E cycles plus the adder depth
// Loops:      add_h: II=1
// Interfaces: y_res [stream]: y_res;
//             state [memory]: ram;
//             count [static]: n;
//             flags [level]: bad, frame
// Parameters: W_E, D_MAX, STATE_SHARE
template <typename Y_RES>
static void state_add(Y_RES &y_res, fb_t ram[D_MAX], len_t n, bool &bad,
                      bool &frame) {
  const len_t words = n / W_E;
  bool nf = false, mk = false, last = false, wmk = false;
  len_t at = 0, wi = 0;
  HLS_UINT(5) k = 0;
  HLS_UINT(VEC_W) held = 0;
add_h:
  for (;;) {
    DK_PIPELINE();
    DK_INDEP(ram);  // every element is read and written in one trip of one command
    if (k == 0) {  // a word's first trip: read it, keep its flags
      const vec_t w = y_res.read();
      last = vec_last(w);
      wmk = vec_stub(w);
      held = w(VEC_W - 1, 0);
    }
    const bool live = wi < words;
    const bool wend = !live || k == STATE_SHARE - 1;  // the word's last trip
    if (live) {
      bool nfc = false;
      for (int l = 0; l < ST_LC; l++) {
        HLS_UNROLL();
        const len_t e = wi * W_E + k * ST_LC + l;
        const fb_t s = fadd_z(ram[e], (fb_t)held(32 * l + 31, 32 * l));
        nfc = nfc | f_nf(s);
        ram[e] = s;
      }
      nf = nf | nfc;
#if STATE_SHARE > 1
      held = held >> (32 * ST_LC);
#endif
    }
    if (wend && last) {
      at = wi;
      mk = wmk;
      break;
    }
    wi = wend ? (len_t)(wi + 1) : wi;
    k = wend ? (HLS_UINT(5))0 : (HLS_UINT(5))(k + 1);
  }
  bad = nf;
  frame = frame_bad(at, words) || mk;
}

// Stage:      state_task
// Function:   The task: one command at a time until END; LOAD, EMIT and ADD answer with
//             their status (0, 3, 8). The state is valid after a good LOAD only (invalid at
//             the call's start): a refused (7), void (0) or misframed (8) LOAD or ADD, and
//             an ADD with a non-finite sum (3), leave it invalid, and an EMIT or ADD of
//             invalid state answers 8 with stubs (kernel contract 3.9 rule 4). A command
//             that does no work reads its frame to last (LOAD, ADD) or writes the stub on
//             h, and on pr_h with PROBE (EMIT); another opcode reads and writes nothing (7);
//             END answers with the commands before it.
// Golden:     model/dk_elem.py::state_task
// Latency:    per command: n / W_E cycles plus about 15
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             emb_h [stream]: emb_h;
//             y_res [stream]: y_res;
//             h [stream]: h;
//             pr_h [stream]: pr_h
// Parameters: D_MAX
template <typename CMD, typename DONE, typename EMB_H, typename Y_RES, typename H, typename PR_H>
static void state_task(CMD &cmd, DONE &done,
                       EMB_H &emb_h, Y_RES &y_res,
                       H &h, PR_H &pr_h) {
  fb_t ram[D_MAX];
  DK_BANK(ram);
  HLS_UINT(64) count = 0;
  bool valid = false;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_STATE, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (state_ok(c) && !vd && (c.opcode == OP_LOAD || valid)) {
      bool bad = false, frame = false;
      if (c.opcode == OP_LOAD) {
        state_load(emb_h, ram, c.arg1, frame);
        valid = !frame;
      } else if (c.opcode == OP_EMIT) {
        state_emit(h, pr_h, ram, c.arg1, (c.flags & FLAG_PROBE) != 0);
      } else {
        state_add(y_res, ram, c.arg1, bad, frame);
        valid = !frame && !bad;
      }
      st = status_of(frame, bad);
    } else if (c.opcode >= OP_LOAD && c.opcode <= OP_ADD) {  // no work: frames all the same
      st = vd ? (byte_t)ST_OK : !state_ok(c) ? (byte_t)ST_REFUSED : (byte_t)ST_FRAME;
      if (c.opcode == OP_LOAD) {
        drain_vec(emb_h);
        valid = false;
      } else if (c.opcode == OP_ADD) {
        drain_vec(y_res);
        valid = false;
      } else {
        h.write(stub_vec());
        if ((c.flags & FLAG_PROBE) != 0) pr_h.write(stub_vec());
      }
    }
    done.write(done_word(c, UNIT_STATE, st, 0));
  }
}
#endif
