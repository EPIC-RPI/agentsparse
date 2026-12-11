// d_rscale: row_scale of the linear engine's rows, routed to the matrix's consumer (kernel
// contract 1.2, 6.1 row_scale, S9 xs, S11 acc, S12-S15; emulator row_scale).
#ifndef D_RSCALE_H
#define D_RSCALE_H
#include "dk_own.h"

#define UNIT_RSCALE 7
#define OP_SCALE 1
#define RS_LEN_MAX (1u << 24)
#define ACC_STUB 127  // S11: the stub mark of a frame's last row (kernel contract 3.9, point 9)

// Stage:      rscale_ok
// Function:   Whether d_rscale accepts a command: SCALE with dest (arg0) at most 3 (0 qkv,
//             1 res, 2 gu, 3 logit) and rows (arg1) in [1, 2^24]; else refused (7).
// Golden:     model/dk_elem.py::rscale_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: none
static inline bool rscale_ok(const cmd_s &c) {
  return c.opcode == OP_SCALE && c.arg0 <= 3 && c.arg1 >= 1 && c.arg1 <= RS_LEN_MAX;
}

// Stage:      rscale_row
// Function:   One row: t = ftz(ldexp(s_x, -e)), y = ftz(f32(acc) * t) with f32 round to
//             nearest even (contract 6.1 row_scale, P4).
// Golden:     model/dkv_emu.py::row_scale
// Latency:    i2f_own and ldexp_own beside each other, then a multiplier
// Interfaces: scale [static]: s_x;
//             row [level]: w;
//             value [level]: return
// Parameters: none
static inline fb_t rscale_row(fb_t s_x, const acc_t &w) {
  const HLS_INT(48) acc = (HLS_INT(48))w(47, 0);
  const HLS_INT(8) e = (HLS_INT(8))w(55, 48);
  return fmul_z(i2f_own((HLS_INT(64))acc), ldexp_own(s_x, e));
}

// Stage:      rscale_job
// Function:   One SCALE: the xs word's s_x, then one acc word a row to the word with
//             last, W_E rows a word on the destination's stream (lane r % W_E), the last
//             word padded with +0.0, last on the count's final word. The output ends with
//             the stub word when the status is not 0: at the row that carries an early
//             last, else in place of the final word (no last on row rows - 1, or that row
//             marked, bit 127: frame; a y non-finite, an infinite t or a product that
//             overflows: bad); rows past the count are dropped. A stub xs (bit 63): the
//             rows dropped, the one-word stub out (frame).
// Golden:     model/dk_elem.py::rscale_task
// Latency:    rows cycles plus the depth of rscale_row
// Loops:      rscale_rowloop: II=1
// Interfaces: xs [stream]: xs;
//             acc [stream]: acc;
//             y_qkv [stream]: y_qkv;
//             y_res [stream]: y_res;
//             y_gu [stream]: y_gu;
//             y_logit [stream]: y_logit;
//             command [static]: dest, rows;
//             flags [level]: bad, frame
// Parameters: W_E
template <typename XS, typename ACC, typename Y_QKV, typename Y_RES, typename Y_GU, typename Y_LOGIT>
static void rscale_job(XS &xs, ACC &acc,
                       Y_QKV &y_qkv, Y_RES &y_res,
                       Y_GU &y_gu, Y_LOGIT &y_logit, byte_t dest,
                       len_t rows, bool &bad, bool &frame) {
  const xs_t xw = xs.read();
  const fb_t s_x = (fb_t)xw(31, 0);
  if (xw[63] == 1) {  // a stub xs (the QUANT before did no work): rows dropped, a stub out
    drain_acc(acc);
    if (dest == 0) y_qkv.write(stub_vec());
    else if (dest == 1) y_res.write(stub_vec());
    else if (dest == 2) y_gu.write(stub_vec());
    else y_logit.write(stub_vec());
    bad = false;
    frame = true;
    return;
  }
  vec_t o = 0;
  HLS_UINT(5) lane = 0;
  bool nf = false, mk = false;
  len_t at = 0;
rscale_rowloop:
  for (len_t r = 0;; r++) {
    DK_PIPELINE();
    const acc_t w = acc.read();
    const bool last = w[ACC_LAST] == 1;
    if (r < rows) {
      const bool lastrow = r == rows - 1;
      const bool early = last && !lastrow;
      const fb_t y = rscale_row(s_x, w);
      nf = nf | f_nf(y);
      o(32 * lane + 31, 32 * lane) = y;
      const bool endstub = lastrow && (!last || w[ACC_STUB] == 1 || nf);
      if (lane == W_E - 1 || lastrow || early) {
        o[VEC_W] = lastrow;
        const vec_t ow = early || endstub ? stub_vec() : o;
        if (dest == 0) y_qkv.write(ow);
        else if (dest == 1) y_res.write(ow);
        else if (dest == 2) y_gu.write(ow);
        else y_logit.write(ow);
        o = 0;
        lane = 0;
      } else {
        lane = lane + 1;
      }
    }
    if (last) {
      at = r;
      mk = w[ACC_STUB] == 1;
      break;
    }
  }
  bad = nf;
  frame = frame_bad(at, rows) || mk;
}

// Stage:      rscale_task
// Function:   The task: one command at a time until END; SCALE answers with its status
//             (0, 3, 8); a refused SCALE reads its xs word and its rows to last and writes
//             a stub on the destination's stream, none for a destination above 3 (7);
//             another opcode reads and writes nothing (7); END with the commands before
//             it.
// Golden:     model/dk_elem.py::rscale_task
// Latency:    per SCALE: rows cycles plus about 20
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             xs [stream]: xs;
//             acc [stream]: acc;
//             y_qkv [stream]: y_qkv;
//             y_res [stream]: y_res;
//             y_gu [stream]: y_gu;
//             y_logit [stream]: y_logit
// Parameters: none
template <typename CMD, typename DONE, typename XS, typename ACC, typename Y_QKV, typename Y_RES, typename Y_GU, typename Y_LOGIT>
static void rscale_task(CMD &cmd, DONE &done,
                        XS &xs, ACC &acc,
                        Y_QKV &y_qkv, Y_RES &y_res,
                        Y_GU &y_gu, Y_LOGIT &y_logit) {
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_RSCALE, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (rscale_ok(c) && !vd) {
      bool bad = false, frame = false;
      rscale_job(xs, acc, y_qkv, y_res, y_gu, y_logit, (byte_t)c.arg0, c.arg1, bad, frame);
      st = status_of(frame, bad);
    } else if (c.opcode == OP_SCALE) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      (void)xs.read();
      drain_acc(acc);
      const byte_t dest = (byte_t)c.arg0;
      if (dest == 0) y_qkv.write(stub_vec());
      else if (dest == 1) y_res.write(stub_vec());
      else if (dest == 2) y_gu.write(stub_vec());
      else if (dest == 3) y_logit.write(stub_vec());
    }
    done.write(done_word(c, UNIT_RSCALE, st, 0));
  }
}
#endif
