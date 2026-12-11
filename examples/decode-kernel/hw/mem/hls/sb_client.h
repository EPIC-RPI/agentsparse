// sb_client: the small-buffer clients (e_rd, g_rd, t_rd on sba; r_rd, p_wr on sbb): the
// tasks of e_rd.h, row_rd.h, t_rd.h and p_wr.h with their own memory master replaced by
// one request / response pair to sb_rd or sb_rw (sb_mux.h). Their commands, output streams
// and command checks are those of the per-task-master forms, which stay (the toys build
// them); only the memory side differs: one request a row or frame, its response to the
// status word, a status 8 or 9 from the mux relayed in the done token. At END each client
// sends its end-of-call request after its last done token.
#ifndef SB_CLIENT_H
#define SB_CLIENT_H
#include "e_rd.h"
#include "p_wr.h"
#include "row_rd.h"
#include "sb_mux.h"
#include "t_rd.h"

namespace dkm {  // this study's names (see mem_words.h)

#define EMB_ROW_BYTES (EMB_ROW_BEATS * BEAT_BYTES)

// Stage:      sb_beats
// Function:   One read of n beats at byte offset off: the request, then each data beat
//             of the response to out, the final one held until the status word: with
//             status 0 it carries last; with any other (9, the mux refused the read and the
//             beats are zeros) one more zero word with last follows, so that the frame is a
//             stub by its length (contract 3.9 point 9, 3.10: S39 and S40 have no mark in
//             place). Returns the status. Not ok: no request, a one-beat zero stub with
//             last (the per-task forms' stub), status 0.
// Golden:     model/dk_mem.py::e_rd_job
// Latency:    n beats at one a cycle plus the mux's round trip
// Loops:      sb_beats_words: II=1
// Interfaces: request [stream]: req;
//             response [stream]: rsp;
//             beats [stream]: out;
//             read [static]: off, n, ok
// Parameters: TB_DEFECT
template <class REQ, class RSP, class OUT>
static byte_t sb_beats(REQ &req, RSP &rsp, OUT &out, HLS_UINT(32) off, len_t n, bool ok) {
  if (!ok) {
    wbeat_t s = 0;
    s[256] = 1;
    out.write(s);
    return ST_OK;
  }
  req.write(sb_req_word(off, n, false, false));
  len_t i = 0;
  bool got = false, fin = false, extra = false;  // the held final beat, the stub's word
  byte_t st = 0;
  wbeat_t h = 0;
  skid2_s<wbeat_t> k;
  skid_init(k);
sb_beats_words:
  while (!got || fin || extra || k.occ != 0) {
    DK_PIPELINE();
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(out, k, occ0);
    bool pushed = false;
    if (occ0 != 2 && fin) {  // the final beat, once its status is known
      wbeat_t o = h;
      o[256] = st == ST_OK;
      skid_push(k, o);
      pushed = true;
      fin = false;
    } else if (occ0 != 2 && extra) {
      wbeat_t z = 0;
      z[256] = 1;
      skid_push(k, z);
      pushed = true;
      extra = false;
    } else if (!got && (i == n - 1 || i == n || occ0 != 2) && !rsp.empty()) {
      sbw_t w = rsp.read();
      if (i < n - 1) {
        w[256] = 0;
        skid_push(k, w);
        pushed = true;
        i++;
      } else if (i == n - 1) {
        h = w;
        i++;
      } else {
        st = w(7, 0);
        got = true;
        fin = true;
        extra = st != ST_OK;
      }
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
  return st;
}

// Stage:      sb_vec_row
// Function:   One read of `words` 512-bit vector words at byte offset off: the request,
//             then each pair of data beats one word to out (the first beat in the low half),
//             the final word held until the status word: with any status but 0 (9: the mux
//             refused the read, the words are zeros) it carries the stub mark, all 16 lanes
//             0xFFFFFFFF (contract 3.9 point 9), then last. Returns the status. Not ok: no
//             request, `words` zero words (the per-task forms' refusal), status 0.
// Golden:     model/dk_mem.py::row_rd_job
// Latency:    2 words beats at one a cycle plus the mux's round trip
// Loops:      sb_vec_beats: II=1
// Interfaces: request [stream]: req;
//             response [stream]: rsp;
//             rows [stream]: out;
//             row [static]: off, words, ok
// Parameters: W_E
template <class REQ, class RSP, class OUT>
static byte_t sb_vec_row(REQ &req, RSP &rsp, OUT &out, HLS_UINT(32) off, len_t words, bool ok) {
  const len_t nb = words * ROW_BEATS_PER_WORD;
  if (ok) req.write(sb_req_word(off, nb, false, false));
  len_t i = 0;
  bool got = !ok, fin = false;  // a refusal reads no response; the held final word
  byte_t st = 0;
  vec_t v = 0, h = 0;
  skid2_s<vec_t> k;
  skid_init(k);
sb_vec_beats:
  while (i < nb || !got || fin || k.occ != 0) {
    DK_PIPELINE();
    const HLS_UINT(2) occ0 = k.occ;
    const bool popped = skid_pop(out, k, occ0);
    bool pushed = false;
    const bool hi = (i % ROW_BEATS_PER_WORD) == ROW_BEATS_PER_WORD - 1;
    const bool data = i < nb;
    if (fin && occ0 != 2) {
      vec_t o = h;
      if (st != ST_OK) o(VEC_W - 1, 0) = ~(HLS_UINT(VEC_W))0;  // the stub mark
      o[VEC_W] = 1;
      skid_push(k, o);
      pushed = true;
      fin = false;
    } else if ((!data && !got && !rsp.empty()) ||  // every read guarded: the loop never stalls
               (data && (!hi || occ0 != 2) && (!ok || !rsp.empty()))) {
      const sbw_t w = ok ? rsp.read() : (sbw_t)0;
      if (!data) {
        st = w(7, 0);
        got = true;
        fin = true;
      } else if (!hi) {
        v(255, 0) = w(255, 0);
        i++;
      } else {
        vec_t o = v;
        o(VEC_W - 1, VEC_W - 256) = w(255, 0);
        if (i == nb - 1 && ok) {
          h = o;  // held for its status
        } else {
          o[VEC_W] = i == nb - 1;
          skid_push(k, o);
          pushed = true;
        }
        i++;
      }
    }
    k.occ = occ0 + (pushed ? 1 : 0) - (popped ? 1 : 0);
  }
  return st;
}

// Stage:      e_rd_token_sb
// Function:   The step's token: arg0, or with the FORCED flag forced[step] from the tokin
//             region (one read of the beat holding it, byte offset SBA_TOK_BASE + 32
//             (step / 8), lane step % 8); st the read's status (0 when nothing is read).
// Golden:     model/dk_mem.py::e_rd_job
// Latency:    the mux's round trip when forced, else 0
// Loops:      e_rd_tok_sb: the request, the data beat, the status word
// Interfaces: command [static]: c;
//             request [stream]: req;
//             response [stream]: rsp;
//             token, status [level]: return, st
// Parameters: SBA_TOK_BASE, VOCAB
template <class REQ, class RSP>
static tokw_t e_rd_token_sb(const cmd_s &c, REQ &req, RSP &rsp, byte_t &st) {
  st = ST_OK;
  if (c.flags & FLAG_VOID) return VOCAB;  // void: no read; refused below
  if (!(c.flags & FLAG_FORCED)) return c.arg0;
  bool sent = false, data = false, got = false;
  beat_t b = 0;
e_rd_tok_sb:
  while (!got) {  // the read only after the request went out (e_rd_token, 194e88f)
    const bool sent0 = sent;
    if (!sent0) {
      sent = NB_WRITE(req, sb_req_word(SBA_TOK_BASE + BEAT_BYTES * (c.step / 8), 1, false, false));
    } else {
      sbw_t w;
      if (NB_READ(rsp, w)) {
        if (!data) {
          b = w(255, 0);
          data = true;
        } else {
          st = w(7, 0);
          got = true;
        }
      }
    }
  }
  tokw_t t = 0;
  for (int q = 0; q < 8; q++) {
    HLS_UNROLL();
    if (q == (int32_t)(c.step % 8)) t = b(32 * q + 31, 32 * q);
  }
  return st == ST_OK ? t : (tokw_t)VOCAB;  // a refused token read: no row, stubs
}

// Stage:      e_rd_task_sb
// Function:   e_rd_task over sba: EMBED commands until END, the token (e_rd_token_sb), its
//             row (sb_beats at SBA_EMB_BASE + EMB_ROW_BYTES tok), the token on tokin and
//             the done token, whose status is 7 for a token not below VOCAB and else the
//             mux's (9: the row's beats are zeros); END: one token, then the end-of-call
//             request.
// Golden:     model/dk_mem.py::e_rd_job
// Latency:    the sum of its commands
// Loops:      e_rd_cmds_sb: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             rows [stream]: row;
//             tokens fed [stream]: tokin;
//             request [stream]: req;
//             response [stream]: rsp
// Parameters: VOCAB, SBA_EMB_BASE
template <class CMD, class DONE, class ROW, class TOKIN, class REQ, class RSP>
static void e_rd_task_sb(CMD &cmd, DONE &done, ROW &row, TOKIN &tokin, REQ &req, RSP &rsp) {
  HLS_UINT(64) ran = 0;
  byte_t first = ST_OK;
e_rd_cmds_sb:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    ran++;
    byte_t st = ST_OK;
    if (c.opcode != OP_EMBED) {
      st = ST_REFUSED;
      done.write(done_word(UNIT_E_RD, st, c.phase, c.layer, 0));
    } else {
      byte_t ts;
      const tokw_t tok = e_rd_token_sb(c, req, rsp, ts);
      const bool ok = tok < VOCAB;
      const byte_t rs = sb_beats(req, rsp, row, SBA_EMB_BASE + EMB_ROW_BYTES * (HLS_UINT(32))tok,
                                 EMB_ROW_BEATS, ok);
      // S33's stub, all ones (contract 3.2), for a refused token or a refused row read
      tokin.write(ok && rs == ST_OK ? tok : (tokw_t)0xFFFFFFFFu);
      const bool vd = (c.flags & FLAG_VOID) != 0;   // a void command answers 0
      st = vd ? (byte_t)ST_OK : ts != ST_OK ? ts : !ok ? (byte_t)ST_REFUSED : rs;
      done.write(done_word(UNIT_E_RD, st, c.phase, c.layer, (HLS_UINT(64))tok));
    }
    if (first == ST_OK) first = st;
  }
  done.write(done_word(UNIT_E_RD, first, PH_END, 0, ran));
  req.write(sb_req_word(0, 0, false, true));
}

// Stage:      row_rd_task_sb
// Function:   row_rd_task over a small buffer: ROW commands until END, the row (arg0, or
//             the step) of `len` f32 at byte offset region + 4 len row (sb_vec_row), the
//             done token with status 7 for a bad count or row (len / W_E zero words, or one
//             word for a bad count, as the per-task form) and else the mux's; END: one
//             token, then the end-of-call request.
// Golden:     model/dk_mem.py::row_rd_job
// Latency:    the sum of its commands
// Loops:      row_rd_cmds_sb: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             request [stream]: req;
//             response [stream]: rsp;
//             rows [stream]: out;
//             build constants [static]: unit, len, by_step, rows, region
// Parameters: W_E, TB_DEFECT
template <class CMD, class DONE, class REQ, class RSP, class OUT>
static void row_rd_task_sb(CMD &cmd, DONE &done, REQ &req, RSP &rsp, OUT &out, byte_t unit,
                           len_t len, bool by_step, len_t rows, HLS_UINT(32) region) {
  HLS_UINT(64) ran = 0;
  byte_t first = ST_OK;
row_rd_cmds_sb:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    ran++;
    byte_t st = ST_REFUSED;
    if (c.opcode == OP_ROW) {
      const len_t r = (by_step ? c.step : c.arg0) + (TB_DEFECT == 6 ? 1 : 0);
      const bool vd = (c.flags & FLAG_VOID) != 0;
      const bool count_ok = c.arg1 == len && !vd;  // void: a stub
      const bool ok = count_ok && (rows == 0 || r < rows);
      const byte_t ms = sb_vec_row(req, rsp, out, region + 4 * len * (HLS_UINT(32))r,
                                   ok ? (len_t)(len / W_E) : (len_t)1, ok);
      st = vd ? (byte_t)ST_OK : !ok ? (byte_t)ST_REFUSED : ms;
    }
    done.write(done_word(unit, st, c.phase, c.layer, 0));
    if (first == ST_OK) first = st;
  }
  done.write(done_word(unit, first, PH_END, 0, ran));
  req.write(sb_req_word(0, 0, false, true));
}

// Stage:      t_rd_task_sb
// Function:   t_rd_task over sba: ROW commands until END, layer arg0's entries
//             (TAB_BEATS beats at SBA_TAB_BASE + 32 TAB_BEATS l, sb_beats), status 7 and a
//             one-beat stub with no request for a bad count, layer or a void command
//             (answered 0), else the mux's status; END: one token, then the end-of-call
//             request.
// Golden:     model/dk_mem.py::t_rd_job
// Latency:    TAB_BEATS beats a command plus the mux's round trip
// Loops:      t_rd_cmds_sb: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             request [stream]: req;
//             response [stream]: rsp;
//             entries [stream]: tab
// Parameters: N_LAYERS, N_KV, HEAD_DIM, SBA_TAB_BASE
template <class CMD, class DONE, class REQ, class RSP, class TAB>
static void t_rd_task_sb(CMD &cmd, DONE &done, REQ &req, RSP &rsp, TAB &tab) {
  HLS_UINT(64) ran = 0;
  byte_t first = ST_OK;
t_rd_cmds_sb:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    ran++;
    byte_t st = ST_REFUSED;
    if (c.opcode == OP_STREAM) {  // ROW = 1, the same opcode value as STREAM
      const bool vd = (c.flags & FLAG_VOID) != 0;
      const bool ok = c.arg1 == TAB_BEATS && c.arg0 < N_LAYERS && !vd;
      const byte_t ms = sb_beats(req, rsp, tab,
                                 SBA_TAB_BASE + BEAT_BYTES * TAB_BEATS * (HLS_UINT(32))c.arg0,
                                 TAB_BEATS, ok);
      st = vd ? (byte_t)ST_OK : !ok ? (byte_t)ST_REFUSED : ms;
    }
    done.write(done_word(UNIT_T_RD, st, c.phase, c.layer, 0));
    if (first == ST_OK) first = st;
  }
  done.write(done_word(UNIT_T_RD, first, PH_END, 0, ran));
  req.write(sb_req_word(0, 0, false, true));
}
// Stage:      sb_status
// Function:   The status word of the request just sent, read in a polling loop of its own:
//             a blocking read written after a write in straight-line code may be scheduled
//             in the same state as the write, or before it (no dependence between the two
//             streams), and then holds back the request it waits on (found in p_frame_sb's
//             schedule, ST_5: the frame's final word and the status read in one state). A
//             loop is a region the read cannot leave.
// Golden:     model/dk_mem.py::sb_mux_job
// Latency:    the mux's answer, one cycle a poll
// Loops:      sb_status_wait: until the status word
// Interfaces: response [stream]: rsp;
//             status [level]: return
// Parameters: none
template <class RSP>
static byte_t sb_status(RSP &rsp) {
  sbw_t w = 0;
  bool got = false;
sb_status_wait:
  while (!got) got = NB_READ(rsp, w);
  return w(7, 0);
}

// The largest probe frame in beats (a tap's header word and codes, a block_in row as
// beats, a frame of query codes): p_wr_sb holds a whole frame before it asks to write it.
#define P_FRAME_BEATS SB_MAX3(D_MODEL / 8, 1 + (D_FF > N_HEADS * HEAD_DIM ? D_FF : N_HEADS * HEAD_DIM) / 32, \
                              1 + D_MODEL / 32)

// Stage:      p_send_frame
// Function:   One write request of `beats` beats at byte offset off from the frame buffer:
//             the header, the beats with last on the final one, then the status word
//             (sb_status). Sent only once the client holds the whole frame, so that sb_rw,
//             which serves one whole request at a time, never waits on a write's data
//             (whose producer may wait on a read through the same master: QCODES' frame
//             on r_rd's row; kernel 2026-11-28).
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    beats + 1 cycles plus the mux's answer
// Loops:      p_send_beats: II=1
// Interfaces: request [stream]: req;
//             response [stream]: rsp;
//             frame [memory]: fb;
//             where [static]: off, beats;
//             status [level]: return
// Parameters: none
template <class REQ, class RSP>
static byte_t p_send_frame(REQ &req, RSP &rsp, const beat_t fb[P_FRAME_BEATS],
                           HLS_UINT(32) off, HLS_UINT(32) beats) {
  if (TB_DEFECT != 11) req.write(sb_req_word(off, beats, true, false));
p_send_beats:
  for (HLS_UINT(32) i = 0; i < beats; i++) {
    DK_PIPELINE();
    sbw_t d = 0;
    d(255, 0) = fb[i];
    d[256] = i == beats - 1;
    req.write(d);
  }
  return sb_status(rsp);
}

// Stage:      p_frame_sb
// Function:   p_frame over sbb: reads one beat-wide probe frame to its last into the frame
//             buffer; only a frame of exactly `want` words, when ok, is written (one request,
//             p_send_frame): a frame of another length is status 8 at the caller and writes
//             nothing (the per-task form writes at most `want` of its words). Returns the
//             words read; ms the mux's status. TB_DEFECT 11 sends the header before the
//             frame is held (the race this buffer removes; negative control).
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    the frame's words, one a cycle, then p_send_frame
// Loops:      p_frame_words_sb: II=1
// Interfaces: frame [stream]: s;
//             request [stream]: req;
//             response [stream]: rsp;
//             frame buffer [memory]: fb;
//             where [static]: off, want, ok;
//             written, status [level]: n_wr, ms
// Parameters: TB_DEFECT
template <class S, class REQ, class RSP>
static HLS_UINT(32) p_frame_sb(S &s, REQ &req, RSP &rsp, beat_t fb[P_FRAME_BEATS],
                               HLS_UINT(32) off, HLS_UINT(32) want, bool ok, HLS_UINT(32) &n_wr,
                               byte_t &ms) {
  if (TB_DEFECT == 11 && ok) req.write(sb_req_word(off, want, true, false));
  HLS_UINT(32) n = 0;
p_frame_words_sb:
  for (bool more = true; more;) {
    DK_PIPELINE();
    const ptap_t w = s.read();
    more = w[256] == 0;
    if (n < P_FRAME_BEATS) fb[n] = w(255, 0);
    n++;
  }
  ms = ST_OK;
  if (ok && n == want) {
    ms = p_send_frame(req, rsp, fb, off, want);
    n_wr += want;
  } else if (TB_DEFECT == 11 && ok) {
    ms = p_send_frame(req, rsp, fb, off, want);  // the defect's header is out: finish it
  }
  return n;
}

// Stage:      p_vec_frame_sb
// Function:   p_vec_frame over sbb: reads one S29 vector frame to its last into the frame
//             buffer, each 512-bit word two beats (lanes 0 to 7 first); only a frame of
//             exactly `want` words, when ok, is written, as 2 want beats (p_send_frame).
//             Returns the words read; ms the mux's status.
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    two cycles a word, then p_send_frame
// Loops:      p_vec_words_sb: II=2 (two beats a word into one buffer)
// Interfaces: frame [stream]: s;
//             request [stream]: req;
//             response [stream]: rsp;
//             frame buffer [memory]: fb;
//             where [static]: off, want, ok;
//             written, status [level]: n_wr, ms
// Parameters: none
template <class S, class REQ, class RSP>
static HLS_UINT(32) p_vec_frame_sb(S &s, REQ &req, RSP &rsp, beat_t fb[P_FRAME_BEATS],
                                   HLS_UINT(32) off, HLS_UINT(32) want, bool ok,
                                   HLS_UINT(32) &n_wr, byte_t &ms) {
  HLS_UINT(32) n = 0;
p_vec_words_sb:
  for (bool more = true; more;) {
    DK_PIPELINE();
    const pvec_t w = s.read();
    more = w[512] == 0;
    if (2 * n + 1 < P_FRAME_BEATS) {
      fb[2 * n] = w(255, 0);
      fb[2 * n + 1] = w(511, 256);
    }
    n++;
  }
  ms = ST_OK;
  if (ok && n == want) {
    ms = p_send_frame(req, rsp, fb, off, 2 * want);
    n_wr += 2 * want;
  }
  return n;
}

// Stage:      p_wr_task_sb
// Function:   p_wr_task over sbb: the same commands, checks and statuses, each record part
//             one write request at byte offset SBB_DUMP_BASE + step REC_BYTES + its offset,
//             sent only once its whole frame is held (p_frame_sb, p_vec_frame_sb; word 0 a
//             one-beat request); a frame of the wrong length (8) writes nothing; the mux's
//             status relayed when the command's own is 0; END: one token, the bytes
//             written, then the end-of-call request.
// Golden:     model/dk_mem.py::p_wr_job
// Latency:    the sum of its commands
// Loops:      p_cmds_sb: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             block inputs [stream]: pr_h;
//             taps [stream]: pr_tap;
//             query codes [stream]: pr_q;
//             tokens [stream]: pr_tok;
//             tokens fed [stream]: pr_tokin;
//             request [stream]: req;
//             response [stream]: rsp;
//             level [static]: probe
// Parameters: N_KV, SBB_DUMP_BASE
template <class CMD, class DONE, class PH, class PT, class PQ, class PK, class PI, class REQ,
          class RSP>
static void p_wr_task_sb(CMD &cmd, DONE &done, PH &pr_h, PT &pr_tap, PQ &pr_q, PK &pr_tok,
                         PI &pr_tokin, REQ &req, RSP &rsp, HLS_UINT(32) probe) {
  DK_INLINE();  // as p_wr_task (T7)
  HLS_UINT(32) n_wr = 0;
  ptin_t tin = 0;
  byte_t first = ST_OK;
  const HLS_UINT(32) rec = p_rec_bytes(probe);
  beat_t fb[P_FRAME_BEATS];  // one frame, held whole before its write request
p_cmds_sb:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    const HLS_UINT(32) rec0 = SBB_DUMP_BASE + (HLS_UINT(32))c.step * rec;
    const HLS_UINT(32) off = rec0 + p_offset(c);
    const bool live = (c.flags & FLAG_VOID) == 0;
    byte_t st = ST_OK, ms = ST_OK;
    if (c.opcode == OP_TOKIN) {
      tin = pr_tokin.read();
      if (tin == 0xFFFFFFFFu) st = ST_FRAME;
    } else if (c.opcode == OP_TOKEN) {
      const ptok_t t = pr_tok.read();
      if (t[255]) st = ST_FRAME;
      if (live && !t[255]) {
        req.write(sb_req_word(rec0, 1, true, false));
        sbw_t d = 0;
        d(255, 0) = p_word0(t, tin, c.step);
        d[256] = 1;
        req.write(d);
        n_wr++;
        ms = sb_status(rsp);
      }
    } else if (c.opcode == OP_BLOCK_IN) {
      const bool ok = live && probe >= 1 && c.layer <= N_LAYERS;
      const HLS_UINT(32) n = p_vec_frame_sb(pr_h, req, rsp, fb, off, D_MODEL / W_E, ok, n_wr, ms);
      st = !ok ? (byte_t)ST_REFUSED : n != D_MODEL / W_E ? (byte_t)ST_FRAME : (byte_t)ST_OK;
    } else if (c.opcode == OP_TAP) {
      const bool ok = live && probe == 2 && c.arg0 <= 4 && (c.arg0 == 4 || c.layer < N_LAYERS);
      const HLS_UINT(32) want = 1 + p_site_bytes(c.arg0) / 32;
      const HLS_UINT(32) n = p_frame_sb(pr_tap, req, rsp, fb, off, want, ok, n_wr, ms);
      st = !ok ? (byte_t)ST_REFUSED : n != want ? (byte_t)ST_FRAME : (byte_t)ST_OK;
    } else if (c.opcode == OP_QCODES) {
      const bool ok = live && probe == 2 && c.layer < N_LAYERS;
      for (HLS_UINT(8) f = 0; f < N_KV; f++) {
        byte_t fs;
        const HLS_UINT(32) n =
            p_frame_sb(pr_q, req, rsp, fb, off + f * QC_BEATS * BEAT_BYTES, QC_BEATS, ok, n_wr, fs);
        if (ok && n != QC_BEATS && st == ST_OK) st = ST_FRAME;
        if (ms == ST_OK) ms = fs;
      }
      if (!ok) st = ST_REFUSED;
    } else {
      st = ST_REFUSED;
    }
    if (st == ST_OK) st = ms;
    if (!live) st = ST_OK;  // a void command answers 0
    done.write(done_word(UNIT_PROBE, st, c.phase, c.layer, 0));
    if (first == ST_OK) first = st;
  }
  done.write(done_word(UNIT_PROBE, first, PH_END, 0, (HLS_UINT(64))n_wr * BEAT_BYTES));
  req.write(sb_req_word(0, 0, false, true));
}
}  // namespace dkm
#endif
