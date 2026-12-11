// e_rd: the embedding-row and forced-token reader on DDR[0] (kernel contract 1.2 d_embed,
// 2.3 EMBED, 3.4 `emb` and `tokin`, C9, C16, C29). The memory half of d_embed under C8:
// per EMBED it takes the step's token (arg0, or forced[step] from `tokin` when the FORCED
// flag is set), reads that token's embedding row (a header word with the row's mantissa and
// exponent, then D_MODEL int8 codes, 32 a word) and sends it as one frame on emb_row
// (a stream this study proposes by name) for d_embed's scaling; the token goes to d_probe on pr_tokin
// (S33). The scaling stays in d_embed (dk-elem): it is float arithmetic.
#ifndef E_RD_H
#define E_RD_H
#include "mem_words.h"

namespace dkm {  // this study's names (see mem_words.h)

#define OP_EMBED 1
#define EMB_ROW_BEATS (1 + D_MODEL / 32)   // header word, then the codes
typedef HLS_UINT(32) tokw_t;               // a token (tokin's element, S33)

// Stage:      e_rd_token
// Function:   The step's token: forced[step] from tokin (one 32-bit read, element index
//             step) when the FORCED flag is set, else arg0; the read is attempted only after
//             the address went out (a loop of non-blocking accesses orders them).
// Golden:     model/dk_mem.py::e_rd_job
// Latency:    the tokin port's round trip when forced, else 0
// Loops:      e_rd_tok: the address, then the token
// Interfaces: command [static]: c;
//             token read address [stream]: ta;
//             token read data [stream]: td;
//             token [level]: return
// Parameters: none
template <class TA, class TD>
static tokw_t e_rd_token(const cmd_s &c, TA &ta, TD &td) {
  if (c.flags & FLAG_VOID) return VOCAB;  // void: no read; refused below
  if (!(c.flags & FLAG_FORCED)) return c.arg0;
  // The read may only be attempted once the address went out: two blocking accesses on two
  // channels in one basic block may be scheduled in either order by Vitis HLS, and the read
  // then waits for an address never sent (the co-simulation hang of 194e88f).
  bool sent = false, got = false;
  tokw_t t = 0;
e_rd_tok:
  while (!got) {
    if (!sent) sent = NB_WRITE(ta, (uint64_t)c.step);
    else got = NB_READ(td, t);
  }
  return t;
}

// Stage:      e_rd_row
// Function:   One embedding row: beat indices tok * EMB_ROW_BEATS onward to the address
//             channel ahead of the data, each beat to emb_row, last on the final beat; a
//             refused token (not below VOCAB) or a void command reads nothing and writes a
//             one-beat stub with last (contract 3.9 as revised at 227ac84).
// Golden:     model/dk_mem.py::e_rd_job
// Latency:    EMB_ROW_BEATS beats at one a cycle plus the memory's round trip
// Loops:      e_rd_beats: II=1
// Interfaces: read address [stream]: ra;
//             read data [stream]: rd;
//             rows [stream]: row;
//             token [static]: tok, ok
// Parameters: D_MODEL
template <class RA, class RD, class ROW>
static void e_rd_row(RA &ra, RD &rd, ROW &row, tokw_t tok, bool ok) {
  const baddr_t base = (baddr_t)tok * EMB_ROW_BEATS;
  const len_t n = ok ? (len_t)EMB_ROW_BEATS : (len_t)1;  // refused or void: a one-word stub
  len_t i_req = 0, i_rsp = 0;
  skid2_s<wbeat_t> k;
  skid_init(k);
e_rd_beats:
  while (i_rsp < n || (ok && i_req < n) || k.occ != 0) {
    DK_PIPELINE();
    if (ok && i_req < n && NB_WRITE(ra, (uint64_t)(base + i_req))) i_req++;
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(row, k, occ0);
    bool pushed = false;
    if (i_rsp < n && occ0 != 2 && (!ok || !rd.empty())) {
      wbeat_t w = 0;
      if (ok) w(255, 0) = rd.read();
      w[256] = i_rsp == n - 1;
      skid_push(k, w);
      pushed = true;
      i_rsp++;
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
}

// Stage:      e_rd_task
// Function:   EMBED commands until END: the token, its row, the token on pr_tokin, one
//             done token (value the token fed; status 7 when it is not below VOCAB); an
//             opcode it does not have answers status 7 and moves nothing; END answers one
//             token, value the commands run, status the call's first nonzero one.
// Golden:     model/dk_mem.py::e_rd_job
// Latency:    the sum of its commands
// Loops:      e_rd_cmds: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             rows [stream]: row;
//             tokens fed [stream]: tokin;
//             read address [stream]: ra;
//             read data [stream]: rd;
//             token read address [stream]: ta;
//             token read data [stream]: td
// Parameters: VOCAB
template <class CMD, class DONE, class ROW, class TOKIN, class RA, class RD, class TA,
          class TD>
static void e_rd_task(CMD &cmd, DONE &done, ROW &row, TOKIN &tokin, RA &ra, RD &rd, TA &ta,
                      TD &td) {
  HLS_UINT(64) ran = 0;
  byte_t first = ST_OK;
e_rd_cmds:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    ran++;
    if (c.opcode != OP_EMBED) {
      done.write(done_word(UNIT_E_RD, ST_REFUSED, c.phase, c.layer, 0));
      if (first == ST_OK) first = ST_REFUSED;
      continue;
    }
    const tokw_t tok = e_rd_token(c, ta, td);
    const bool ok = tok < VOCAB;
    e_rd_row(ra, rd, row, tok, ok);
    tokin.write(ok ? tok : (tokw_t)0xFFFFFFFFu);  // S33's stub: all ones (contract 3.2)
    const bool vd = (c.flags & FLAG_VOID) != 0;  // a void command answers 0 (a review)
    done.write(done_word(UNIT_E_RD, (ok || vd) ? (byte_t)ST_OK : (byte_t)ST_REFUSED, c.phase,
                         c.layer, (HLS_UINT(64))tok));
    if (first == ST_OK && !ok && !vd) first = ST_REFUSED;
  }
  done.write(done_word(UNIT_E_RD, first, PH_END, 0, ran));
}
}  // namespace dkm
#endif
