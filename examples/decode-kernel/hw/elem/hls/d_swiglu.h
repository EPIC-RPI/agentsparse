// d_swiglu: SwiGLU on interleaved gate/up pairs (kernel contract 1.2, C5, 6.1 swiglu, P3;
// emulator swiglu, sigmoid).
#ifndef D_SWIGLU_H
#define D_SWIGLU_H
#include "dk_own.h"

#define UNIT_SWIGLU 15
#define OP_SWIGLU 1
#define LEN_MAX (1u << 24)  // longest count a streaming task accepts
#define HALF_W (VEC_W / 2)  // the bits of W_E / 2 results
#define SW_PC (W_E / 2 / SWIGLU_SHARE)  // gate/up pairs a cycle: SWIGLU_SHARE words' worth share an evaluator
#define SW_CB (32 * SW_PC)             // result bits a cycle
#if SW_PC < 1 || SW_PC * SWIGLU_SHARE * 2 != W_E
#error "SWIGLU_SHARE divides W_E / 2 (1, 2, 4, 8 at W_E = 16)"
#endif

// Stage:      swiglu_ok
// Function:   Whether d_swiglu accepts a command: SWIGLU with n (arg1, the outputs) a
//             multiple of 64 in [64, 2^24]; any other is refused (status 7).
// Golden:     model/dk_elem.py::swiglu_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: none
static inline bool swiglu_ok(const cmd_s &c) {
  return c.opcode == OP_SWIGLU && (c.arg1 & 63) == 0 && c.arg1 >= 64 && c.arg1 <= LEN_MAX;
}

// Stage:      swiglu_pair
// Function:   One output: sg = sigmoid(g), a = ftz(g * sg), out = ftz(a * u), in that
//             order (contract 6.1); signed zeros kept (-20 * 0 = -0, P9 (g)).
// Golden:     model/dkv_emu.py::swiglu
// Latency:    sig_eval, then two multipliers
// Interfaces: gate and up [level]: g, u;
//             output [level]: return
// Parameters: none
static inline fb_t swiglu_pair(fb_t g, fb_t u) {
  return fmul_z(fmul_z(g, sig_eval(g)), u);
}

// Stage:      swiglu_job
// Function:   One SWIGLU: y_gu words in (lane 2i gate, 2i + 1 up) to the word with last,
//             each giving W_E / 2 outputs, SW_PC of them a trip (SWIGLU_SHARE trips a
//             word: that many words' worth of pairs share one sigmoid and two
//             multipliers; the same operations at every setting), shifted into an output
//             word written every second input word (last on the count's final one). The
//             output ends with the stub word when the status is not 0: at the input word
//             that carries an early last, else in place of the final word (the input
//             without last there, or its last word the stub word: frame; an output
//             non-finite, a NaN gate or a product that overflows: bad); words past the
//             count are read and dropped. y_gu arrives a word per 25 cycles in the kernel
//             (16 rows of the weight stream), so SWIGLU_SHARE up to 8 delays nothing.
// Golden:     model/dk_elem.py::swiglu_task
// Latency:    SWIGLU_SHARE cycles a word (2 n / W_E words) plus the depth of swiglu_pair
// Loops:      swiglu_word: II=1
// Interfaces: y_gu [stream]: y_gu;
//             mq [stream]: mq;
//             count [static]: n;
//             flags [level]: bad, frame
// Parameters: W_E, SWIGLU_SHARE
template <typename Y_GU, typename MQ>
static void swiglu_job(Y_GU &y_gu, MQ &mq, len_t n, bool &bad,
                       bool &frame) {
  const len_t words = 2 * n / W_E;
  HLS_UINT(VEC_W) acc = 0, held = 0;
  bool nf = false, mk = false, last = false, wmk = false;
  len_t at = 0, wi = 0;
  HLS_UINT(5) k = 0;
swiglu_word:
  for (;;) {
    DK_PIPELINE();
    if (k == 0) {  // a word's first trip: read it, keep its flags
      const vec_t w = y_gu.read();
      last = vec_last(w);
      wmk = vec_stub(w);
      held = w(VEC_W - 1, 0);
    }
    const bool live = wi < words;
    const bool wend = !live || k == SWIGLU_SHARE - 1;  // the word's last trip
    if (live) {
      HLS_UINT(SW_CB) part = 0;
      bool nfc = false;
      for (int i = 0; i < SW_PC; i++) {
        HLS_UNROLL();
        const fb_t y = swiglu_pair((fb_t)held(64 * i + 31, 64 * i), (fb_t)held(64 * i + 63, 64 * i + 32));
        nfc = nfc | f_nf(y);
        part(32 * i + 31, 32 * i) = y;
      }
      nf = nf | nfc;
      acc = (acc >> SW_CB) | ((HLS_UINT(VEC_W))part << (VEC_W - SW_CB));
#if SWIGLU_SHARE > 1
      held = held >> (2 * SW_CB);
#endif
      if (wend) {
        const bool fin = wi == words - 1;
        if (fin ? (!last || wmk || nf) : last) {
          mq.write(stub_vec());
        } else if (wi[0] == 1) {
          vec_t o = acc;
          o[VEC_W] = fin;
          mq.write(o);
        }
      }
    }
    if (wend && last) {
      at = wi;
      mk = wmk;
      break;
    }
    if (wend) {
      wi = wi + 1;
      k = 0;
    } else {
      k = k + 1;
    }
  }
  bad = nf;
  frame = frame_bad(at, words) || mk;
}

// Stage:      swiglu_task
// Function:   The task: one command at a time until END; SWIGLU answers with its status
//             (0, 3, 8); a refused SWIGLU reads its frame to last and writes a stub (7);
//             another opcode reads and writes nothing (7); END with the commands before it.
// Golden:     model/dk_elem.py::swiglu_task
// Latency:    per SWIGLU: 2 n / W_E cycles plus about 40
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             y_gu [stream]: y_gu;
//             mq [stream]: mq
// Parameters: none
template <typename CMD, typename DONE, typename Y_GU, typename MQ>
static void swiglu_task(CMD &cmd, DONE &done,
                        Y_GU &y_gu, MQ &mq) {
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_SWIGLU, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (swiglu_ok(c) && !vd) {
      bool bad = false, frame = false;
      swiglu_job(y_gu, mq, c.arg1, bad, frame);
      st = status_of(frame, bad);
    } else if (c.opcode == OP_SWIGLU) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      drain_vec(y_gu);
      mq.write(stub_vec());
    }
    done.write(done_word(c, UNIT_SWIGLU, st, 0));
  }
}
#endif
