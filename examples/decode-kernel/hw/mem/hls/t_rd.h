// t_rd: the kvtab reader on DDR[0] (kernel contract 3.7, C8, C9; a review:
// the read master of kvtab had no owner). Per ROW command it streams layer l's N_KV
// kvtab entries (KVTAB_STRIDE bytes each: descriptor template, sigma, the key scales, the
// held sv beat's seed) as 256-bit beats with last on the final one, for d_qkv's BUILD.
// One invocation a call. The stream (`kvtab_rd`) and the command are proposed to the
// kernel by name.
#ifndef T_RD_H
#define T_RD_H
#include "w_rd.h"

namespace dkm {  // this study's names (see mem_words.h)

#define KVTAB_STRIDE (96 + 8 * HEAD_DIM + 32)  // bytes of one entry (contract 3.7, section 4)
#define TAB_BEATS (N_KV * KVTAB_STRIDE / 32)   // one layer's entries

// Stage:      t_rd_task
// Function:   ROW commands until END: arg0 the layer, arg1 the beats, which must be
//             TAB_BEATS, the layer below L, the command not void; the entries of that
//             layer through w_rd's stream core (beats from layer TAB_BEATS on, last on the
//             final one), else status 7 and a one-beat stub with no read. One done token
//             a command; END: one token, the commands run, with the call's first nonzero
//             status.
// Golden:     model/dk_mem.py::t_rd_job
// Latency:    TAB_BEATS beats a command at one a cycle plus the memory's round trip
// Loops:      t_rd_cmds: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             entries [stream]: tab
// Parameters: N_LAYERS, N_KV, HEAD_DIM
template <class CMD, class DONE, class RA, class RD, class TAB>
static void t_rd_task(CMD &cmd, DONE &done, RA &ra, RD &rd, TAB &tab) {
  HLS_UINT(64) ran = 0;
  byte_t first = ST_OK;
t_rd_cmds:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    ran++;
    if (c.opcode != OP_STREAM) {  // ROW = 1, the same opcode value as STREAM
      done.write(done_word(UNIT_T_RD, ST_REFUSED, c.phase, c.layer, 0));
      if (first == ST_OK) first = ST_REFUSED;
      continue;
    }
    const bool ok = c.arg1 == TAB_BEATS && c.arg0 < N_LAYERS && (c.flags & FLAG_VOID) == 0;
    cmd_s s = c;
    s.flags = 0;
    s.arg0 = ok ? (len_t)(c.arg0 * TAB_BEATS) : (len_t)0;
    s.arg1 = ok ? (len_t)TAB_BEATS : (len_t)0;  // 0 beats: w_rd_stream's one-beat stub
    w_rd_stream(s, ra, rd, tab);
    const bool vd = (c.flags & FLAG_VOID) != 0;  // a void command answers 0 (a review)
    done.write(done_word(UNIT_T_RD, (ok || vd) ? (byte_t)ST_OK : (byte_t)ST_REFUSED, c.phase,
                         c.layer, 0));
    if (first == ST_OK && !ok && !vd) first = ST_REFUSED;
  }
  done.write(done_word(UNIT_T_RD, first, PH_END, 0, ran));
}
}  // namespace dkm
#endif
