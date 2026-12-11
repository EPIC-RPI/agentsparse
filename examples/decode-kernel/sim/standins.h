// Behavioural stand-ins of the decode kernel's units that are RTL, memory tasks or not yet
// built, for the software-simulated kernel (the study's kernel_sim.cpp, not in this snapshot; the TAPA stand-in graphs include them too). Each speaks the kernel
// contract's commands, done tokens (one a command, one or the declared counters at END) and
// frames; none is hardware. What each does, and where its values come from:
//
// - e_rd, g_rd, r_rd, kt_rd, w_rd (memory tasks, dk-mem): read the packed tables
//   the host wrote (embedding, gains, rotary table) from memory arrays; kt_rd sends the
//   layer only (d_qkv replays); w_rd sends beat counts only.
// - lin4 (RTL, lin4): the exact integer rows of the emulator's lin (acc = sum_g m
//   sum_c w (x - z), the head's two nibbles) computed from the emulator's tensors, after
//   checking each weight port's beat count against the layout (contract 3.6).
// - d_qkv (not built): REPLAY. It checks its input frame (qkv_r) bit for bit against the
//   emulator's trace and sends the emulator's codes (k, v, sv, q, kappa) for that step and
//   layer; a mismatch is status 2 and counted.
// - kv_app (dk-mem): appends the token to the history arrays, acknowledges.
// - attn (RTL, op_spa): the emulator's dense attention P5 in integers, over the history
//   (prompt + appended), from the frame's codes and kappa; ends after attn_frames frames.
// - attn_rmux and kv_mem (dk-mem): only their END tokens, after the engines' end of
//   call and the appenders' END.
// - d_probe (dk-mem): writes every probe frame it reads as a text line.
#ifndef DK_STANDINS_H
#define DK_STANDINS_H
#include <cstring>
#include <fstream>
#include <map>

#include "d_small.h"
#include "glue.h"

struct Data;  // the including program's (kernel_sim.cpp in the study)
extern Data D_;

typedef HLS_UINT(257) wb_t;    // a weight beat and last (S10)
typedef HLS_UINT(32) u32w_t;

static inline done_t tok(byte_t unit, byte_t st, byte_t ph, byte_t ly, uint64_t v) {
  done_t d = 0;
  d(63, 0) = v;
  d(71, 64) = unit;
  d(79, 72) = st;
  d(87, 80) = ph;
  d(95, 88) = ly;
  return d;
}

static inline vec_t vec_of(const float *x, int n, int wi) {
  vec_t w = 0;
  for (int l = 0; l < W_E; l++) {
    float f = (wi * W_E + l < n) ? x[wi * W_E + l] : 0.0f;
    uint32_t b;
    memcpy(&b, &f, 4);
    w(32 * l + 31, 32 * l) = b;
  }
  w[VEC_W] = (wi + 1) * W_E >= n;
  return w;
}
#endif
