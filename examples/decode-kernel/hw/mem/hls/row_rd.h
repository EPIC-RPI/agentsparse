// row_rd: a reader of one float32 row of a table on DDR, for g_rd (the norm gains,
// stream S36 gain_rd) and r_rd (the rotary table, stream S37 rope_rd) (kernel contract
// 1.2, 2.3 g_rd ROW / r_rd ROW, 3.4; C8, C9, K1). One ROW command reads one row of `len`
// float32 (len * 4 bytes, beat aligned) and sends it as 512-bit words of W_E lanes, the
// low beat in lanes 0..7, last on the final word.
#ifndef ROW_RD_H
#define ROW_RD_H
#include "mem_words.h"

namespace dkm {  // this study's names (see mem_words.h)

#define OP_ROW 1
#define VEC_W (32 * W_E)                     // data bits of a vector word
#define ROW_BEATS_PER_WORD (VEC_W / 256)     // 2 at W_E = 16
typedef HLS_UINT(VEC_W + 1) vec_t;           // S36, S37: lanes, last at bit VEC_W

// Stage:      row_rd_row
// Function:   One accepted row: beat indices base .. base + len / 8 - 1 to the address
//             channel ahead of the data, each pair of returned beats one vector word (the
//             first beat in the low half), last on the final word; a refused command
//             (ok false) reads nothing and writes len / W_E zero words, or one word when
//             the count itself is refused (contract 3.9).
// Golden:     model/dk_mem.py::row_rd_job
// Latency:    len / 8 beats at one a cycle plus the memory's round trip
// Loops:      row_rd_beats: II=1
// Interfaces: read address [stream]: ra;
//             read data [stream]: rd;
//             rows [stream]: out;
//             row [static]: base, words, ok
// Parameters: W_E
template <class RA, class RD, class OUT>
static void row_rd_row(RA &ra, RD &rd, OUT &out, baddr_t base, len_t words, bool ok) {
  const len_t nb = words * ROW_BEATS_PER_WORD;
  len_t i_req = 0, i_rsp = 0;
  vec_t v = 0;
  skid2_s<vec_t> k;
  skid_init(k);
row_rd_beats:
  while (i_rsp < nb || (ok && i_req < nb) || k.occ != 0) {  // every address out, every word on
    DK_PIPELINE();
    if (ok && i_req < nb && NB_WRITE(ra, (uint64_t)(base + i_req))) i_req++;
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(out, k, occ0);
    bool pushed = false;
    const bool hi = (i_rsp % ROW_BEATS_PER_WORD) == ROW_BEATS_PER_WORD - 1;
    if (i_rsp < nb && (!hi || occ0 != 2) && (!ok || !rd.empty())) {  // a low beat needs no room
      const beat_t x = ok ? (beat_t)rd.read() : (beat_t)0;
      if (!hi) {
        v(255, 0) = x;
      } else {
        vec_t o = v;
        o(VEC_W - 1, VEC_W - 256) = x;
        o[VEC_W] = i_rsp == nb - 1;
        skid_push(k, o);
        pushed = true;
      }
      i_rsp++;
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
}

// Stage:      row_rd_task
// Function:   ROW commands until END. The row is arg0 (g_rd) or the command's step
//             (r_rd: the rope buffer's row s holds position pos0 + s, contract 3.4; arg0,
//             the position, is information only); the count arg1 must be the row length
//             `len` and the row below `rows` (0: no bound), else status 7. One done token
//             a command (value 0); END answers one token, value the commands run, status
//             the call's first nonzero one (contract 3.9 as revised in K1).
// Golden:     model/dk_mem.py::row_rd_job
// Latency:    the sum of its commands
// Loops:      row_rd_cmds: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             rows [stream]: out;
//             build constants [static]: unit, len, by_step, rows
// Parameters: W_E, TB_DEFECT
template <class CMD, class DONE, class RA, class RD, class OUT>
static void row_rd_task(CMD &cmd, DONE &done, RA &ra, RD &rd, OUT &out, byte_t unit,
                        len_t len, bool by_step, len_t rows) {
  HLS_UINT(64) ran = 0;
  byte_t first = ST_OK;
row_rd_cmds:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    ran++;
    if (c.opcode != OP_ROW) {
      done.write(done_word(unit, ST_REFUSED, c.phase, c.layer, 0));
      if (first == ST_OK) first = ST_REFUSED;
      continue;
    }
    const len_t row = (by_step ? c.step : c.arg0) + (TB_DEFECT == 6 ? 1 : 0);
    const bool count_ok = c.arg1 == len && (c.flags & FLAG_VOID) == 0;  // void: a stub
    const bool ok = count_ok && (rows == 0 || row < rows);
    const baddr_t base = (baddr_t)row * (len / 8);
    row_rd_row(ra, rd, out, base, ok ? (len_t)(len / W_E) : (len_t)1, ok);  // else a stub
    const bool vd = (c.flags & FLAG_VOID) != 0;  // a void command answers 0 (a review)
    done.write(done_word(unit, (ok || vd) ? (byte_t)ST_OK : (byte_t)ST_REFUSED, c.phase,
                         c.layer, 0));
    if (first == ST_OK && !ok && !vd) first = ST_REFUSED;
  }
  done.write(done_word(unit, first, PH_END, 0, ran));
}
}  // namespace dkm
#endif
