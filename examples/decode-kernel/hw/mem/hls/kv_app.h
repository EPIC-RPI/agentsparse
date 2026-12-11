// kv_app: the K/V appender of one KV head (kernel contract 1.2, 3.5 "Append" as revised
// in K1, S17-S21, C7, C27/N5). Per APPEND it turns one token's six-word append frame into
// the write bursts of its raw page: the held sv beat whole, the keys, the values, each cut
// at 4 KiB; it acknowledges the token after every burst's response. The address arithmetic
// follows an earlier K/V-writer study's write_token (hw/hls/kvw_stages.h at 09d5caa: page beat, sv
// beat, keys at 2T + D slot, values at 2T + TD + D slot), without its byte enables (C27
// withdrawn) and with the 4 KiB split of model/dk_kv.py (R1b).
#ifndef KV_APP_H
#define KV_APP_H
#include "kv_mem.h"

namespace dkm {  // this study's names (see mem_words.h)

#define OP_APPEND 1
#define KV_TOK_WORDS 6                   // S17: header, keys, values, sv beat
#define KV_CODE_BEATS (HEAD_DIM / 32)    // beats of one token's keys (and of its values)
#define KV_MAX_BURSTS 5                  // sv, keys, values, each cut at most once
typedef HLS_UINT(32) kvack_t;            // S18: [7:0] status, [15:8] layer, [31:16] step

struct kv_tok_s {
  HLS_UINT(32) page_addr;
  HLS_UINT(8) slot, layer;
  HLS_UINT(16) sv;
  HLS_UINT(32) step;
  beat_t w[KV_TOK_WORDS];
  len_t words;
};

// Stage:      kv_tok_read
// Function:   Reads one S17 frame to its last word (contract 3.9: a short or long frame
//             is read to last and is a framing error); keeps the first six words and the
//             header's fields.
// Golden:     model/dk_mem.py::kv_app_job
// Latency:    the frame's words, one a cycle
// Loops:      kv_tok_words: II=1
// Interfaces: append frames [stream]: tok;
//             token [level]: t
// Parameters: none
template <class TOK>
static void kv_tok_read(TOK &tok, kv_tok_s &t) {
  t.words = 0;
kv_tok_words:
  for (;;) {
    DK_PIPELINE();
    const wbeat_t x = tok.read();
    if (t.words < KV_TOK_WORDS) t.w[t.words] = x(255, 0);
    t.words++;
    if (x[256]) break;
  }
  t.page_addr = t.w[0](31, 0);
  t.slot = t.w[0](39, 32);
  t.sv = t.w[0](55, 40);
  t.layer = t.w[0](63, 56);
  t.step = t.w[0](95, 64);
}

// Stage:      kv_tok_status
// Function:   The append's status in the contract's order: ST_VOID for a void command
//             (answered 0, no write); 8 when the frame is not six words or its sv is 0 (a
//             zero-filled frame: no real append has one, C23; contract 3.2 at c7f237e); 2
//             when the header's layer or step is not the command's, the slot is not below
//             T, the page address is not beat aligned, or the held beat's slot does not
//             hold the header's sv; 5 when the token's page passes the port's buffer
//             (page_addr + RAW_PAGE > kv_bytes: dk_kv.token_fits, contract 3.9 at
//             edc092d), so a token is written whole or not at all; else 0. A nonzero
//             status issues no burst.
// Golden:     model/dk_mem.py::kv_app_job
// Latency:    combinational
// Interfaces: command [level]: c;
//             token [level]: t;
//             bound [static]: kv_bytes;
//             status [level]: return
// Parameters: PAGE_T, RAW_PAGE
static inline byte_t kv_tok_status(const cmd_s &c, const kv_tok_s &t, HLS_UINT(64) kv_bytes) {
  if (c.flags & FLAG_VOID) return ST_VOID;  // a void command: its frame read, no write
  if (t.words != KV_TOK_WORDS || t.sv == 0) return ST_FRAME;  // sv 0: a zero-filled frame
  HLS_UINT(16) held = 0;
  for (int32_t q = 0; q < PAGE_T; q++) {
    HLS_UNROLL();
    if (q == t.slot) held = t.w[5](16 * q + 15, 16 * q);
  }
  // sv is at least 1 in every real append (C23): a zero-filled frame (a refusing
  // producer's) always fails here, so it never writes zero beats at byte 0 of the port
  const bool bad = t.layer != c.layer || t.step != c.step || t.slot >= PAGE_T ||
                   t.page_addr % BEAT_BYTES != 0 || held != t.sv;
  if (bad) return ST_CONTENT;
  // the whole page inside the buffer: a bound per burst would let the sv beat land and the
  // values not (kv_bytes is a whole number of 4 KiB blocks, not of pages)
  const bool fits = (HLS_UINT(64))t.page_addr + RAW_PAGE <= kv_bytes;
  return fits ? (byte_t)ST_OK : (byte_t)ST_WRITE;
}

// Stage:      kv_burst
// Function:   One write of `beats` beats from t.w[first] at byte address a, issued as one
//             burst, or as two cut at the 4 KiB boundary inside it (lower part first; R1b):
//             a burst word on aw, then its beats on w with all strobes set and last on
//             each burst's final beat. Returns the bursts issued.
// Golden:     model/dk_kv.py::append_bursts
// Latency:    beats + bursts cycles while aw and w take them
// Loops:      kv_burst_beats: II=1
// Interfaces: bursts [stream]: aw;
//             burst beats [stream]: w;
//             token [level]: t
// Parameters: TB_DEFECT
template <class AW, class W>
static HLS_UINT(3) kv_burst(AW &aw, W &w, const kv_tok_s &t, HLS_UINT(32) a, int32_t first,
                            int32_t beats) {
  const HLS_UINT(32) cut = (a / KB4 + 1) * KB4;
  const HLS_UINT(32) end = a + beats * BEAT_BYTES;
  const int32_t n0 = (end > cut && TB_DEFECT != 4) ? (int32_t)((cut - a) / BEAT_BYTES) : beats;
kv_burst_beats:
  for (int32_t i = 0; i < beats; i++) {
    DK_PIPELINE();
    if (i == 0 || i == n0) {  // a burst word before each part's beats
      kvaw_t h = 0;
      h(31, 0) = i == 0 ? a : cut;
      h(39, 32) = i == 0 ? n0 - 1 : beats - n0 - 1;
      aw.write(h);
    }
    kvw_t x = 0;
    x(255, 0) = t.w[first + i];
    x(287, 256) = 0xFFFFFFFFu;
    x[288] = i == n0 - 1 || i == beats - 1;
    w.write(x);
  }
  return n0 < beats ? 2 : 1;
}

// Stage:      kv_append
// Function:   One APPEND: read the frame, check it, write the held sv beat at the page
//             address, the keys at page + 2T + D slot and the values at page + 2T + TD +
//             D slot, wait for every burst's response (status 5 on one not OKAY), then
//             the ack (S18) and the done token; a token whose page passes kv_bytes is
//             refused (status 5) before any burst. Returns the bursts written.
// Golden:     model/dk_mem.py::kv_app_job
// Latency:    the frame's six words, 2 D / 32 + 1 beats and up to five burst words, then
//             the port's write round trip
// Loops:      kv_resp: one response a trip
// Interfaces: commands [static]: c;
//             append frames [stream]: tok;
//             acks [stream]: ack;
//             done [stream]: done;
//             bursts [stream]: aw;
//             burst beats [stream]: w;
//             burst responses [stream]: b;
//             port buffer bytes [static]: kv_bytes
// Parameters: PAGE_T, HEAD_DIM, TB_DEFECT
template <class TOK, class ACK, class DONE, class AW, class W, class B>
static HLS_UINT(3) kv_append(const cmd_s &c, TOK &tok, ACK &ack, DONE &done, AW &aw, W &w,
                             B &b, byte_t &first, HLS_UINT(64) kv_bytes) {
  kv_tok_s t;
  kv_tok_read(tok, t);
  byte_t st = kv_tok_status(c, t, kv_bytes);
  HLS_UINT(3) nb = 0;  // a nonzero status (ST_VOID included) issues no burst
  if (st == ST_OK) {
    const HLS_UINT(32) pa = t.page_addr;
    kv_tok_s t2 = t;
    if (TB_DEFECT == 5) {  // the held beat not kept: only this slot's sv (negative control)
      t2.w[5] = 0;
      t2.w[5](16 * (t.slot % PAGE_T) + 15, 16 * (t.slot % PAGE_T)) = t.sv;
    }
    nb += kv_burst(aw, w, t2, pa, 5, 1);
    nb += kv_burst(aw, w, t2, pa + 2 * PAGE_T + HEAD_DIM * t.slot, 1, KV_CODE_BEATS);
    nb += kv_burst(aw, w, t2, pa + 2 * PAGE_T + PAGE_T * HEAD_DIM + HEAD_DIM * t.slot,
                   1 + KV_CODE_BEATS, KV_CODE_BEATS);
  }
kv_resp:
  for (HLS_UINT(3) i = 0; i < nb; i++) {
    const kvb_t r = b.read();
    if (r(1, 0) != BRESP_OKAY && st == ST_OK) st = ST_WRITE;
  }
  // the ack (S18, a one-word stream) carries the status, nonzero being its stub; a void
  // command writes the stub (8) and answers 0 (contract 3.9 as revised at 227ac84)
  kvack_t a = 0;
  a(7, 0) = st == ST_VOID ? (byte_t)ST_FRAME : st;
  if (st == ST_VOID) st = ST_OK;
  a(15, 8) = t.layer;
  a(31, 16) = t.step(15, 0);
  ack.write(a);
  done.write(done_word(UNIT_KV_APP, st, c.phase, c.layer, 0));
  if (first == ST_OK) first = st;
  return nb;
}

// Stage:      kv_app_task
// Function:   Commands in order until END: APPEND as above; an opcode it does not have
//             reads and writes nothing and answers status 7; END sends the end word on aw
//             (the memory task's write side ends) and one counter token, the bursts
//             written, with the call's first nonzero status (contract 3.9 as revised in K1).
// Golden:     model/dk_mem.py::kv_app_job
// Latency:    the sum of its commands
// Loops:      kv_app_cmds: one command a trip
// Interfaces: commands [stream]: cmd;
//             done [stream]: done;
//             append frames [stream]: tok;
//             acks [stream]: ack;
//             bursts [stream]: aw;
//             burst beats [stream]: w;
//             burst responses [stream]: b;
//             port buffer bytes [static]: kv_bytes
// Parameters: none
template <class CMD, class DONE, class TOK, class ACK, class AW, class W, class B>
static void kv_app_task(CMD &cmd, DONE &done, TOK &tok, ACK &ack, AW &aw, W &w, B &b,
                        HLS_UINT(64) kv_bytes) {
  HLS_UINT(64) bursts = 0;
  byte_t first = ST_OK;
kv_app_cmds:
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) break;
    if (c.opcode == OP_APPEND) {
      bursts += kv_append(c, tok, ack, done, aw, w, b, first, kv_bytes);
    } else {
      done.write(done_word(UNIT_KV_APP, ST_REFUSED, c.phase, c.layer, 0));
      if (first == ST_OK) first = ST_REFUSED;
    }
  }
  kvaw_t e = 0;
  e[40] = 1;
  aw.write(e);
  done.write(done_word(UNIT_KV_APP, first, PH_END, 0, bursts));
}
}  // namespace dkm
#endif
