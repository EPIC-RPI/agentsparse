// d_rope: rotary embedding of the query and key heads, rotate-half pairs from the packed
// table row (kernel contract 1.2, C4, C6, 3.4 rope buffer, 6.1 rope; emulator rope_apply).
#ifndef D_ROPE_H
#define D_ROPE_H
#include "dk_fp.h"

#define UNIT_ROPE 8
#define OP_ROPE 1
#define HALF_HD (HEAD_DIM / 2)
#define HEAD_WORDS (HEAD_DIM / W_E)          // words of one head
#define GROUP_HEADS (G_Q + 2)                // a group: G_Q query heads, k, v (C4)
#define GROUP_ROWS (GROUP_HEADS * HEAD_DIM)
#define RP_LEN_MAX (1u << 24)
#define RP_LC (W_E / ROPE_SHARE)  // lanes a cycle: ROPE_SHARE words' worth of lanes share a rotator
#define RP_CB (32 * RP_LC)       // result bits a cycle
#if RP_LC < 1 || RP_LC * ROPE_SHARE != W_E || (HEAD_DIM / 2) % RP_LC != 0
#error "ROPE_SHARE divides W_E, and W_E / ROPE_SHARE divides HEAD_DIM / 2"
#endif

// Stage:      rope_ok
// Function:   Whether d_rope accepts a command: ROPE with rows (arg1) a positive multiple
//             of (G_Q + 2) HEAD_DIM, at most 2^24; any other is refused (status 7).
// Golden:     model/dk_elem.py::rope_task
// Latency:    combinational
// Interfaces: command [level]: c;
//             accepted [level]: return
// Parameters: HEAD_DIM, G_Q
static inline bool rope_ok(const cmd_s &c) {
  return c.opcode == OP_ROPE && c.arg1 >= GROUP_ROWS && c.arg1 <= RP_LEN_MAX &&
         c.arg1 % GROUP_ROWS == 0;
}

// Stage:      rope_table
// Function:   The table row of the position: rope_tab to its word with last, the first
//             HEAD_DIM / W_E words kept, cos[i] for i < HEAD_DIM / 2, then sin[i] (contract
//             3.4); frame when last is not on word HEAD_DIM / W_E - 1 or the last word is
//             the stub word.
// Golden:     model/dk_elem.py::rope_task
// Latency:    HEAD_DIM / W_E cycles
// Loops:      tab_word: II=1
// Interfaces: rope_tab [stream]: rope_tab;
//             table [level]: cs, sn;
//             framing [level]: frame
// Parameters: HEAD_DIM, W_E
template <typename ROPE_TAB>
static void rope_table(ROPE_TAB &rope_tab, fb_t cs[HALF_HD], fb_t sn[HALF_HD],
                       bool &frame) {
  len_t at = 0;
  bool mk = false;
tab_word:
  for (len_t wi = 0;; wi++) {
    DK_PIPELINE();
    const vec_t w = rope_tab.read();
    if (wi < HEAD_WORDS) {
      for (int l = 0; l < W_E; l++) {
        HLS_UNROLL();
        const uint16_t e = (uint16_t)(wi * W_E + l);
        if (e < HALF_HD) cs[e] = lane_get(w, l);
        else sn[e - HALF_HD] = lane_get(w, l);
      }
    }
    if (vec_last(w)) {
      at = wi;
      mk = vec_stub(w);
      break;
    }
  }
  frame = frame_bad(at, HEAD_WORDS) || mk;
}

// Stage:      rope_elem
// Function:   Element c of a rotated head: c < HEAD_DIM / 2: lo' = (x_lo cos - x_hi sin);
//             else hi' = (x_lo sin + x_hi cos), pair (c, c + HEAD_DIM / 2), each product
//             flushed, then the flushed add (contract 6.1), the adder registered before
//             its normaliser (fadd_reg). DEFECT = 4 plants the pair order swapped (x_lo
//             and x_hi exchanged; negative control).
// Golden:     model/dkv_emu.py::rope_apply
// Latency:    a multiplier, the adder's two halves and a register
// Interfaces: pair [level]: x_lo, x_hi;
//             table [level]: cs, sn;
//             half [level]: hi;
//             element [level]: return
// Parameters: DEFECT
static inline fb_t rope_elem(fb_t x_lo, fb_t x_hi, fb_t cs, fb_t sn, bool hi) {
#if DEFECT == 4
  const fb_t a = x_hi, b = x_lo;
#else
  const fb_t a = x_lo, b = x_hi;
#endif
  // two multipliers and one adder whatever the half (a - b is a + (-b), IEEE), the adder
  // with a register before its normaliser (fadd_reg: d_rope's timing in the kernel build)
  const fb_t p = fmul_z(a, hi ? sn : cs), q = fmul_z(b, hi ? cs : sn);
  return fadd_reg(p, hi ? q : (fb_t)(q ^ F_SIGN));
}

// Stage:      rope_job
// Function:   One ROPE: rows / W_E words of y_qkv in, the same words out on qkv_r one
//             head later: the input word t goes to the head buffer t / HEAD_WORDS of two
//             (double buffer), and output word t - HEAD_WORDS is computed from the head
//             before, so a word goes in and a word comes out each cycle. In each group the
//             G_Q query heads and the key head are rotated, the value head passes; bad
//             when a rotated output is non-finite (the value head is not an op's result).
//             A word's W_E outputs are computed RP_LC a trip, ROPE_SHARE trips a word
//             (that many words' worth of lanes share one rotator: two multipliers and an
//             adder a lane; the same operations at every setting); y_qkv arrives a word
//             per 25 cycles in the kernel, so ROPE_SHARE up to 16 delays nothing.
//             qkv_r ends with the stub word when the status is not 0: at trip j for an
//             early last on input word j (the loop's one early exit, on last and the
//             count alone: the mark's 512-bit compare in the exit test cost the loop its
//             interval), else in place of the final word: the input without last on word
//             words - 1 or with the stub word there (frame; a longer frame is then read to
//             last), or a non-finite output (bad).
// Golden:     model/dk_elem.py::rope_task
// Latency:    (rows / W_E + HEAD_DIM / W_E) ROPE_SHARE cycles plus the multiplier and adder depth
// Loops:      rope_word: II=1
// Interfaces: y_qkv [stream]: y_qkv;
//             qkv_r [stream]: qkv_r;
//             table [level]: cs, sn;
//             count [static]: rows;
//             flags [level]: bad, frame
// Parameters: HEAD_DIM, G_Q, W_E, ROPE_SHARE
template <typename Y_QKV, typename QKV_R>
static void rope_job(Y_QKV &y_qkv, QKV_R &qkv_r,
                     const fb_t cs[HALF_HD], const fb_t sn[HALF_HD], len_t rows, bool &bad,
                     bool &frame) {
  fb_t xh[2][HEAD_DIM];
  DK_REGS(xh);
  const len_t words = rows / W_E;
  HLS_UINT(8) in_j = 0, out_j = 0, out_kind = 0;
  bool in_b = false, out_b = false, nf = false, ended = false, early = false, endstub = false;
  len_t at = 0, tw = 0;
  HLS_UINT(5) k = 0;
  HLS_UINT(VEC_W) o = 0;
rope_word:
  for (;;) {  // (words + HEAD_WORDS) ROPE_SHARE trips: a word in at a word's first trip
    DK_PIPELINE();
    if (k == 0 && tw < words) {
      const vec_t w = y_qkv.read();
      ended = vec_last(w);
      at = tw;
      early = ended && tw != words - 1;  // the loop's early exit: last and the count only
      if (tw == words - 1 && (!ended || vec_stub(w))) endstub = true;
      for (int l = 0; l < W_E; l++) {
        HLS_UNROLL();
        xh[in_b][in_j * W_E + l] = lane_get(w, l);
      }
      in_b = in_j == HEAD_WORDS - 1 ? !in_b : in_b;
      in_j = in_j == HEAD_WORDS - 1 ? (HLS_UINT(8))0 : (HLS_UINT(8))(in_j + 1);
    }
    if (early) {
      qkv_r.write(stub_vec());
      break;
    }
    const bool wend = k == ROPE_SHARE - 1;  // the word's last trip
    if (tw >= HEAD_WORDS) {
      HLS_UINT(RP_CB) part = 0;
      bool nfc = false;
      for (int l = 0; l < RP_LC; l++) {
        HLS_UNROLL();
        const HLS_UINT(8) c = out_j * W_E + k * RP_LC + l;
        const bool hi = c >= HALF_HD;
        const HLS_UINT(8) cl = hi ? (HLS_UINT(8))(c - HALF_HD) : c;
        const fb_t x = xh[out_b][c];
        const bool pass = out_kind == GROUP_HEADS - 1;  // the value head
        const fb_t y =
            pass ? x : rope_elem(xh[out_b][cl], xh[out_b][cl + HALF_HD], cs[cl], sn[cl], hi);
        nfc = nfc | (!pass && f_nf(y));
        part(32 * l + 31, 32 * l) = y;
      }
      nf = nf | nfc;
#if ROPE_SHARE > 1
      o = (o >> RP_CB) | ((HLS_UINT(VEC_W))part << (VEC_W - RP_CB));
#else
      o = part;
#endif
      if (wend) {
        const bool fin = tw == words + HEAD_WORDS - 1;
        vec_t ow = o;
        ow[VEC_W] = fin;
        qkv_r.write(fin && (nf || endstub) ? stub_vec() : ow);
        const bool head_end = out_j == HEAD_WORDS - 1;
        out_b = head_end ? !out_b : out_b;
        out_kind = !head_end ? out_kind
                   : out_kind == GROUP_HEADS - 1 ? (HLS_UINT(8))0 : (HLS_UINT(8))(out_kind + 1);
        out_j = head_end ? (HLS_UINT(8))0 : (HLS_UINT(8))(out_j + 1);
      }
    }
    if (wend && tw == words + HEAD_WORDS - 1) break;
    tw = wend ? (len_t)(tw + 1) : tw;
    k = wend ? (HLS_UINT(5))0 : (HLS_UINT(5))(k + 1);
  }
  if (!ended) {  // the count's words came without last: drop the rest of the frame
    drain_vec(y_qkv);
    at = words;
  }
  bad = nf;
  frame = early || endstub || frame_bad(at, words);
}

// Stage:      rope_task
// Function:   The task: one command at a time until END; ROPE reads its table row and
//             rows and answers with its status (0, 3, 8; a misframed table row: y_qkv read
//             to last, a stub qkv_r); a refused ROPE reads both frames to last and writes a
//             stub (7); another opcode reads and writes nothing (7); END with the commands
//             before it.
// Golden:     model/dk_elem.py::rope_task
// Latency:    per ROPE: (rows + 2 HEAD_DIM) / W_E cycles plus about 20
// Loops:      cmd_loop: II=none (one command a trip, not pipelined)
// Interfaces: cmd [stream]: cmd;
//             done [stream]: done;
//             rope_tab [stream]: rope_tab;
//             y_qkv [stream]: y_qkv;
//             qkv_r [stream]: qkv_r
// Parameters: none
template <typename CMD, typename DONE, typename ROPE_TAB, typename Y_QKV, typename QKV_R>
static void rope_task(CMD &cmd, DONE &done,
                      ROPE_TAB &rope_tab, Y_QKV &y_qkv,
                      QKV_R &qkv_r) {
  HLS_UINT(64) count = 0;
cmd_loop:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(done_word(c, UNIT_ROPE, ST_OK, count));
      break;
    }
    count++;
    byte_t st = ST_REFUSED;
    const bool vd = (c.flags & FLAG_VOID) != 0;
    if (rope_ok(c) && !vd) {
      bool bad = false, ft = false, fx = false;
      fb_t cs[HALF_HD], sn[HALF_HD];
      DK_REGS(cs);
      DK_REGS(sn);
      rope_table(rope_tab, cs, sn, ft);
      if (ft) {
        drain_vec(y_qkv);
        qkv_r.write(stub_vec());
      } else {
        rope_job(y_qkv, qkv_r, cs, sn, c.arg1, bad, fx);
      }
      st = status_of(ft || fx, bad);
    } else if (c.opcode == OP_ROPE) {  // refused: its frames all the same
      if (vd) st = ST_OK;  // void: the same frames, answer 0
      drain_vec(rope_tab);
      drain_vec(y_qkv);
      qkv_r.write(stub_vec());
    }
    done.write(done_word(c, UNIT_ROPE, st, 0));
  }
}
#endif
