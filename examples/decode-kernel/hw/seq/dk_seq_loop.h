// dk_seq's loops: one phase (issue and collect), END, the stat words, the call. Commands
// leave on one bus tagged with their command port (cmd_demux spreads them), tokens arrive on
// one bus tagged with their done port (done_merge gathers them): Vitis HLS 2023.2 crashed
// generating the RTL of this loop on arrays of streams (a framework limitation noted by the study).
// Included by dk_seq.h; see there.
#ifndef DK_SEQ_LOOP_H
#define DK_SEQ_LOOP_H

// Stage:      seq_tick
// Function:   The clock's latest value: one non-blocking read of the time source (K_seq_clk's
//             counter, offered on a FIFO of depth 2), the last value kept when it has none.
//             Never a blocking read: no loop of the sequencer waits on the clock (hang
//             classes 1 and 2, hw/walkthrough.md). A value is a few cycles old when read
//             every trip; after a stretch without reads, the first two are as old as the
//             stretch (the FIFO's), so a time is taken only where reads ran just before.
// Golden:     none (the clock words have no golden value: seq_table.TIMING_WORDS)
// Latency:    combinational
// Interfaces: time source [stream]: clk;
//             latest value [level]: now
// Parameters: none
template <typename CLK>
static inline void seq_tick(CLK &clk, clk_t &now) {
  SQ_INLINE();
  if (!clk.empty()) now = clk.read();
}

// Stage:      seq_sync
// Function:   A fresh time after a stretch without clock reads (the call's start, the end
//             of the checks, a DRAIN token, the call's end): the clock's FIFO read empty
//             (values that waited in it are as old as the stretch), then the next value
//             that arrives taken. Each loop at most SQ_CLK_SYNC trips, pipeline off, every
//             read non-blocking (hang classes 1 and 2): when K_seq_clk refills the FIFO as
//             fast as it is read, the first loop ends at its bound having read every old
//             value, and the value kept is as fresh as one read in a pipelined loop.
// Golden:     none (the clock words: seq_table.TIMING_WORDS)
// Latency:    at most 2 SQ_CLK_SYNC trips (a few when the FIFO empties at once)
// Loops:      clk_sync_old: II=none; clk_sync_new: II=none
// Interfaces: time source [stream]: clk;
//             latest value [level]: now
// Parameters: none
template <typename CLK>
static void seq_sync(CLK &clk, clk_t &now) {
  bool empty = false, got = false;
clk_sync_old:
  for (uint8_t i = 0; i < SQ_CLK_SYNC; i++) {
    SQ_NOPIPE()
    empty = clk.empty();
    if (empty) break;
    now = clk.read();
  }
clk_sync_new:
  for (uint8_t i = 0; i < SQ_CLK_SYNC; i++) {
    SQ_NOPIPE()
    got = !clk.empty();
    if (got) {
      now = clk.read();
      break;
    }
  }
}

// Stage:      seq_issue
// Function:   The write half of a phase trip: row r's word, tagged with its unit's command
//             port, to the command bus when the bus has room (full() first, so the write
//             never blocks), or nothing when the row's probe level is off; r advances when
//             the row is written or skipped. A written row with a done port counts on that
//             port; returns the tokens it will owe (0 when nothing was written). A port with
//             nothing outstanding starts its busy span at now (bstart, a small memory
//             indexed by done port: one write a trip).
// Golden:     model/dk_seq.py::phase_cmds
// Latency:    combinational before the write
// Interfaces: command bus [stream]: cmd;
//             row [level]: r;
//             place and scalars [static]: ph, ly, s, tok, extra, c;
//             counts [memory]: n_iss, n_ans, issued, ntok;
//             busy spans [memory]: bstart; clock [level]: now;
//             tokens owed [level]: return
// Parameters: KCFG (the table)
template <typename CMD>
static inline uint16_t seq_issue(uint8_t &r, uint8_t ph, uint8_t ly, u32 s, u32 tok,
                                 uint8_t extra, const seq_scal &c, CMD &cmd,
                                 uint8_t n_iss[SQ_N_DONE], const uint8_t n_ans[SQ_N_DONE],
                                 u32 issued[SQ_N_DONE], const uint8_t ntok[SQ_N_DONE],
                                 span_t bstart[SQ_N_DONE], clk_t now) {
  SQ_INLINE();
  const bool on = SQ_R_WHEN[r] == 0 || c.probe >= SQ_R_WHEN[r];
  const u32 a0 = seq_arg(SQ_R_A0K[r], SQ_R_A0V[r], s, ly, c.pos0, tok, c.hq_f);
  const u32 a1 = seq_arg(SQ_R_A1K[r], SQ_R_A1V[r], s, ly, c.pos0, tok, c.hq_f);
  bus_t w = 0;
  w(127, 0) = seq_word(r, ph, ly, s, a0, a1, c, extra);
  w(135, 128) = SQ_R_PORT[r];
  const bool room = on && !cmd.full();
  if (room) cmd.write(w);
  const uint8_t dp = SQ_R_DP[r];
  uint16_t inc = 0;
  if (room && dp != 0xFF) {
    if (n_iss[dp] == n_ans[dp]) bstart[dp] = (span_t)now;
    n_iss[dp]++;
    issued[dp]++;
    inc = ntok[dp];
  }
  if (!on || room) r++;
  return inc;
}

// Stage:      seq_end_tok
// Function:   One END token (phase 15), whenever it arrives: a count-terminated unit
//             (attn_rmux, kv_mem) sends its END tokens when its count is reached, which can
//             be during the last phases. A merged port's tokens come in any order (S34 and
//             S35 merge by scan, glue.h::done_scan), so a token is placed by its own fields:
//             its inst ([103:96], the merge's input) and counter ([95:88]) give the stat word
//             base + counter lstride + inst. Status 4 (and no write) when its unit or phase
//             is not the port's, its inst or counter is out of range, or the port has sent
//             all its END tokens already (k at or past the count); the one token of a unit
//             with no counter must carry the commands it ran (else 4). The END refusal kept
//             is the lowest (port, token).
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    combinational before the stat word's write
// Interfaces: token and its index [static]: t, sel, k;
//             call state [memory]: issued, words, erank, ebest
// Parameters: KCFG (the done ports, the stat words)
static inline void seq_end_tok(const bus_t &t, uint8_t sel, uint8_t k,
                               const u32 issued[SQ_N_DONE], u64 words[SQ_N_WORDS],
                               uint16_t &erank, seq_first &ebest) {
  SQ_INLINE();
  const uint8_t mg = SQ_DP_MERGED[sel], inst = t(103, 96), cx = t(95, 88);
  const uint16_t base = SQ_DP_ENDBASE[sel];
  const bool over = k >= SQ_DP_ENDTOK[sel];
  const bool bad = (uint8_t)t(71, 64) != SQ_DP_UID[sel] || (uint8_t)t(87, 80) != PH_END ||
                   over || inst >= mg || (uint16_t)cx * mg >= SQ_DP_ENDTOK[sel];
  uint8_t code = bad ? (uint8_t)ST_ORDER : (uint8_t)t(79, 72);
  if (!bad && base != 0) {
    words[base + (uint16_t)cx * SQ_DP_ENDLS[sel] + inst] = t(63, 0);
  } else if (!bad && (u64)t(63, 0) != (u64)issued[sel]) {
    code = ST_ORDER;
  }
  const uint16_t rk = (uint16_t)sel * SQ_KMAX + (over ? (uint8_t)(SQ_KMAX - 1) : k);
  if (code != 0 && rk < erank) {
    erank = rk;
    ebest.set = true;
    ebest.code = code;
    ebest.unit = SQ_DP_UID[sel];
    ebest.layer = cx;
  }
}

// Stage:      seq_take
// Function:   The phase's best refusal, updated one trip after a token's check (pv: a
//             nonzero token was checked last trip, with rank p_rk): kept when its rank is
//             lower (the earliest row, then token). Planted DEFECT 1 keeps the last.
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    combinational
// Interfaces: pending check [level]: pv, p_rk, p_code, p_unit;
//             best so far [level]: rank, b_code, b_unit
// Parameters: DEFECT
static inline void seq_take(bool &pv, uint16_t p_rk, uint8_t p_code, uint8_t p_unit,
                            uint16_t &rank, uint8_t &b_code, uint8_t &b_unit) {
  SQ_INLINE();
  if (pv && (DEFECT == 1 || p_rk < rank)) {
    rank = p_rk;
    b_code = p_code;
    b_unit = p_unit;
  }
  pv = false;
}

// Stage:      seq_phase_init
// Function:   A phase's per-port counters at its start: nothing issued, nothing answered,
//             token index 0; the tokens a command and the unit id of each done port from
//             the table (registers, so a trip reads them without a ROM access).
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    combinational (unrolled)
// Loops:      phase_init: II=1 (unrolled)
// Interfaces: counters [memory]: n_iss, n_ans, kc, ntok, uid
// Parameters: KCFG (the done ports)
static inline void seq_phase_init(uint8_t n_iss[SQ_N_DONE], uint8_t n_ans[SQ_N_DONE],
                                  uint8_t kc[SQ_N_DONE], uint8_t ntok[SQ_N_DONE],
                                  uint8_t uid[SQ_N_DONE]) {
  SQ_INLINE();
phase_init:
  for (uint8_t p = 0; p < SQ_N_DONE; p++) {
    HLS_UNROLL();
    n_iss[p] = 0;
    n_ans[p] = 0;
    kc[p] = 0;
    ntok[p] = SQ_DP_NTOK[p];
    uid[p] = SQ_DP_UID[p];
  }
}

// Stage:      seq_phase
// Function:   One phase: the rows of its kind written in row order on the command bus
//             (seq_issue), while the done bus is read, one token a trip. A token names its
//             done port; it is taken when that port has a command outstanding, else held
//             until the port's command is written (a unit cannot answer before its
//             command; the hold only covers a bench that offers tokens early). The k-th
//             command a port answers in this phase is its k-th enabled row (SQ_PROWS), so
//             a token is checked against that row (seq_token_code) without a queue; the
//             phase's best refusal is the earliest row's first nonzero token. The argmax's
//             first token sets the next token. Ends when every row is written and no
//             token is owed. The clock is read every trip (seq_tick); a port's busy span
//             runs from the issue that found it idle (seq_issue) to the token that leaves it
//             idle, and is added to busy[port] then (a span never crosses a phase: a phase
//             ends with nothing owed). bstart and busy are small memories indexed by done
//             port (LUT RAM, the caller's): one write of bstart and one read-modify-write of
//             busy a trip at most, through one subtractor and one adder.
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    the phase's longest unit, plus one trip per row and per token
// Loops:      phase_loop: II=2 (one write and one read a trip)
// Interfaces: command bus [stream]: cmd;
//             done bus [stream]: done;
//             time source [stream]: clk;
//             place and scalars [static]: ph, ly, s, tok, extra, c;
//             call state [memory]: issued, got, words, erank, ebest, t, held, best, token,
//               trips, now, bstart, busy
// Parameters: KCFG (the table: ports, rows), DEFECT
template <typename CMD, typename DONE, typename CLK>
static void seq_phase(uint8_t ph, uint8_t ly, u32 s, u32 tok, uint8_t extra, const seq_scal &c,
                      CMD &cmd, DONE &done, CLK &clk,
                      u32 issued[SQ_N_DONE], uint8_t got[SQ_N_DONE], u64 words[SQ_N_WORDS],
                      uint16_t &erank, seq_first &ebest, bus_t &t, bool &held,
                      seq_first &best, u32 &token, u64 &trips, clk_t &now,
                      span_t bstart[SQ_N_DONE], sq_acc_t busy[SQ_N_DONE]) {
  uint8_t n_iss[SQ_N_DONE], n_ans[SQ_N_DONE], kc[SQ_N_DONE], ntok[SQ_N_DONE], uid[SQ_N_DONE];
  SQ_REGS(n_iss) SQ_REGS(n_ans) SQ_REGS(kc) SQ_REGS(ntok) SQ_REGS(uid)
  seq_phase_init(n_iss, n_ans, kc, ntok, uid);
  const uint8_t lvl = c.probe > 2 ? (uint8_t)2 : (uint8_t)c.probe;
  const uint16_t prow0 = ((uint16_t)ph * 3 + lvl) * SQ_N_DONE * SQ_QD;
  uint8_t r = SQ_PH_FIRST[ph];
  const uint8_t r_end = SQ_PH_LAST[ph];
  uint16_t rank = NO_RANK, owed = 0;
  uint8_t b_code = 0, b_unit = 0;
  u32 tok_out = token;
  u64 n_trips = 0;
  bool early = false, pv = false;
  uint16_t p_rk = 0;
  uint8_t p_code = 0, p_unit = 0;
phase_loop:
  for (;;) {
    SQ_PIPELINE(2)
    seq_tick(clk, now);
    seq_take(pv, p_rk, p_code, p_unit, rank, b_code, b_unit);
    // the registered token: taken or not decided from its port and the counters only
    // the bus tag is checked before it indexes anything: an unknown port is a stray token
    const uint8_t tag = t(135, 128);
    const bool bad_tag = tag >= SQ_N_DONE;
    const uint8_t sel = bad_tag ? (uint8_t)0 : tag;
    const bool is_end = held && !bad_tag && (uint8_t)t(87, 80) == PH_END;
    const bool is_early = held && !bad_tag && !is_end && ntok[sel] == 0;
    const bool is_cmd = held && !bad_tag && !is_end && !is_early && n_iss[sel] != n_ans[sel];
    // a token of this phase (its phase and layer fields) that no command can own (every
    // row written, none owed, its port answered: contract 3.9, a token out of order) is
    // status 4, not a hold that blocks the done bus (a review); a token
    // naming another phase is held for it (a bench offers tokens early; on the card a
    // stray one is then checked against its port's next command, status 4 there)
    const bool here = (uint8_t)t(87, 80) == ph && (uint8_t)t(95, 88) == ly;
    const bool stray = held && !is_end && !is_early && !is_cmd &&
                       (bad_tag || (r >= r_end && owed == 0 && here));
    const bool take = is_end || is_early || is_cmd || stray;
    if (r >= r_end && owed == 0 && !take) break;  // a held token then waits for its phase
    if (is_end) {  // an END token before END (see seq_end_tok)
      seq_end_tok(t, sel, got[sel], issued, words, erank, ebest);
      got[sel] = got[sel] == 0xFF ? got[sel] : (uint8_t)(got[sel] + 1);
    }
    early = early || (is_early && (uint8_t)t(79, 72) != 0);  // attn_rmux's early token
    // a command's token, branch-free so that its check (ROM, status, rank) stays off the
    // take decision and the counters' update
    const uint8_t k = kc[sel];
    const uint8_t row = SQ_PROWS[prow0 + (uint16_t)sel * SQ_QD + n_ans[sel]];
    const uint8_t code = seq_token_code(t(127, 0), sel, uid[sel], ph, ly, k, true);
    // the first-issued command with a nonzero code (the earliest row, then token), whatever
    // the code: commands go out in dataflow order, so a consumer's 8 follows its producer's
    // code (the kernel's dk_graph at edc092d); the rank update one trip later (seq_take)
    pv = (is_cmd && code != 0) || stray;
    p_rk = stray ? (uint16_t)0x7FFF : (uint16_t)((uint16_t)row * 32 | k);  // a stray:
    p_code = stray ? (uint8_t)ST_ORDER : code;  // after every command's code
    p_unit = stray ? (bad_tag ? (uint8_t)0 : uid[sel]) : uid[sel];
    // planted DEFECT 2: the argmax never fed back
    const bool arg = DEFECT != 2 && is_cmd && sel == SQ_DP_ARGMAX && k == 0;
    tok_out = arg ? (u32)t(31, 0) : tok_out;
    const bool last_tok = k + 1 == ntok[sel];
    if (is_cmd) {
      const uint8_t na = n_ans[sel] + (last_tok ? 1 : 0);
      kc[sel] = last_tok ? (uint8_t)0 : (uint8_t)(k + 1);
      n_ans[sel] = na;
      if (last_tok && na == n_iss[sel]) busy[sel] = busy[sel] + (span_t)((span_t)now - bstart[sel]);
    }
    const uint16_t dec = is_cmd ? (uint16_t)1 : (uint16_t)0;
    // the next token into the register when it is free or freed this trip
    bool held_next = held && !take;
    if (!held_next && !done.empty()) {
      t = done.read();
      held_next = true;
    }
    held = held_next;
    // the write half after the read half: a token is matched against the commands
    // written before this trip (one trip later at worst)
    const uint16_t inc = r < r_end ? seq_issue(r, ph, ly, s, tok, extra, c, cmd, n_iss, n_ans,
                                                      issued, ntok, bstart, now)
                                   : (uint16_t)0;
    owed = owed + inc - dec;
    n_trips++;
  }
  token = tok_out;
  trips += n_trips;
  best.set = rank != NO_RANK || early;
  best.code = rank != NO_RANK ? b_code : (uint8_t)ST_KVREAD;
  best.unit = rank != NO_RANK ? b_unit : (uint8_t)UNIT_RMUX;
  best.layer = ly;
  best.phase = ph;
  best.step = s;
}

// Stage:      seq_end
// Function:   END: the END word on the command bus once per command port, in port order
//             (blocking), then every END token not yet taken during the phases, each by
//             seq_end_tok.
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    the slowest unit's END plus one trip per token
// Loops:      end_cmd: II=1 (one blocking write a trip); end_owed: II=1;
//             end_loop: II=2 (one read a trip)
// Interfaces: command bus [stream]: cmd;
//             done bus [stream]: done;
//             time source [stream]: clk;
//             scalars and counts [static]: c, issued;
//             registered token [static]: t0, held;
//             call state [memory]: got, words, erank, ebest, trips, now
// Parameters: KCFG (the table: ports, END tokens, stat words)
template <typename CMD, typename DONE, typename CLK>
static void seq_end(const seq_scal &c, CMD &cmd, DONE &done, CLK &clk,
                    const u32 issued[SQ_N_DONE], uint8_t got[SQ_N_DONE], u64 words[SQ_N_WORDS],
                    uint16_t &erank, seq_first &ebest, bus_t t0, bool held, u64 &trips,
                    clk_t &now) {
  const cmd_t w = seq_end_word(c);
end_cmd:
  for (uint8_t p = 0; p < SQ_N_CMD; p++) {
    bus_t b = 0;
    b(127, 0) = w;
    b(135, 128) = p;
    cmd.write(b);
    seq_tick(clk, now);
  }
  uint16_t owed = 0;
end_owed:
  for (uint8_t p = 0; p < SQ_N_DONE; p++)
    owed += got[p] < SQ_DP_ENDTOK[p] ? (uint16_t)(SQ_DP_ENDTOK[p] - got[p]) : (uint16_t)0;
  u64 n_trips = 0;
  bool first = held;  // the phases' registered token, if one is left
end_loop:
  while (owed != 0) {
    SQ_PIPELINE(2)
    seq_tick(clk, now);
    const bus_t t = first ? t0 : done.read();
    first = false;
    const uint8_t tag = t(135, 128);
    const uint8_t sel = tag >= SQ_N_DONE ? (uint8_t)0 : tag;
    n_trips++;
    if (tag >= SQ_N_DONE || ((uint8_t)t(87, 80) != PH_END && SQ_DP_NTOK[sel] != 0)) {
      // an unknown port, or a command's token after the last phase: status 4 at END
      const uint16_t rk = (uint16_t)SQ_N_DONE * SQ_KMAX;
      if (rk < erank) {
        erank = rk;
        ebest.set = true;
        ebest.code = ST_ORDER;
        ebest.unit = tag >= SQ_N_DONE ? (uint8_t)0 : SQ_DP_UID[sel];
        ebest.layer = 0;
      }
      continue;
    }
    if ((uint8_t)t(87, 80) != PH_END) continue;  // an early token at END: in its END token
    seq_end_tok(t, sel, got[sel], issued, words, erank, ebest);
    if (got[sel] < SQ_DP_ENDTOK[sel]) owed--;
    got[sel] = got[sel] == 0xFF ? got[sel] : (uint8_t)(got[sel] + 1);
  }
  trips += n_trips;
  ebest.phase = PH_END;
  ebest.step = c.n_steps;
}

// Stage:      seq_final
// Function:   The stat words of the call (contract 3.9) on the stat stream, word 0 to the
//             last, the last write flagged: magic, status, steps done, progress, the trip
//             counts (total, per phase kind), the END counters, eos, mode, probe, n_steps,
//             pos0; then the clock words: clk_cycles (t_end, the synced time after the last
//             END token, minus t_call, the call's start), cycles per phase kind, busy
//             cycles per done port. Then the stop word to K_seq_clk and SQ_CLK_DRAIN
//             trips of non-blocking reads, so that no value of this call is left on the
//             clock's FIFO for the next call (the FIFO is not reset between calls).
// Golden:     model/dk_seq.py::RefSeq.run (the clock words: none, seq_table.TIMING_WORDS)
// Latency:    one stat word a cycle (the stat layout's word count), plus SQ_CLK_DRAIN
// Loops:      trip_words: II=1; clk_phase_words: II=1; clk_words: II=1;
//             stat_out: II=1; clk_drain: II=1
// Interfaces: stat [stream]: stat;
//             time source [stream]: clk; stop [stream]: stop;
//             call values [static]: c, first, steps_done, progress, trips, ph_trips, t_call,
//               t_end, ph_clk, busy;
//             stat words [memory]: words; clock [level]: now
// Parameters: KCFG (the stat layout)
template <typename STAT, typename CLK, typename STOP>
static void seq_final(STAT &stat, CLK &clk, STOP &stop, const seq_scal &c,
                      const seq_first &first, u32 steps_done, u64 progress, u64 trips,
                      const u64 ph_trips[6], clk_t t_call, clk_t t_end, const sq_acc_t ph_clk[6],
                      const sq_acc_t busy[SQ_N_DONE], clk_t &now, u64 words[SQ_N_WORDS]) {
  u64 st = 0;
  if (first.set) {
    st(7, 0) = first.code;
    st(15, 8) = first.unit;
    st(23, 16) = first.layer;
    st(31, 24) = first.phase;
    st(63, 32) = first.step;
  }
  words[0] = SQ_STAT_MAGIC;
  words[1] = st;
  words[2] = steps_done;
  words[3] = progress;
  words[4] = trips;
trip_words:
  for (uint8_t i = 0; i < 6; i++) words[5 + i] = ph_trips[i];
  words[SQ_W_PRB + 1] = c.eos;
  words[SQ_W_PRB + 2] = c.mode;
  words[SQ_W_PRB + 3] = c.probe;
  words[SQ_W_PRB + 4] = c.n_steps;
  words[SQ_W_PRB + 5] = c.pos0;
  words[SQ_W_CLK] = (clk_t)(t_end - t_call);
clk_phase_words:
  for (uint8_t i = 0; i < 6; i++) words[SQ_W_CLKPH + i] = ph_clk[i];
clk_words:
  for (uint8_t p = 0; p < SQ_N_DONE; p++) words[SQ_W_BUSY + p] = busy[p];  // one a trip
stat_out:
  for (uint16_t i = 0; i < SQ_N_WORDS; i++) {
    SQ_PIPELINE(1)
    stat_t w = 0;
    w(63, 0) = words[i];
    w(79, 64) = i;
    w[80] = i == SQ_N_WORDS - 1;
    stat.write(w);
  }
  stop.write((clk_stop_t)1);
clk_drain:
  for (uint8_t i = 0; i < SQ_CLK_DRAIN; i++) {
    SQ_PIPELINE(1)
    seq_tick(clk, now);
  }
}

// Stage:      seq_drain
// Function:   On a call refused before its first step (status 1 or 7): d_qkv DRAIN and
//             d_anorm DRAIN (phase 15, arg1 the attn_frames scalar), so that d_qkv feeds
//             and d_anorm reads that many stub frames per engine and every engine ends on
//             its count (C13); their two tokens taken; then END as usual. Their busy spans
//             run from the DRAIN words (now: synced by the caller just before) to their
//             tokens (a seq_sync after each: drain_wait's reads block).
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    the engines' attn_frames stub frames
// Loops:      drain_wait: II=none (a seq_sync inside)
// Interfaces: command bus [stream]: cmd;
//             done bus [stream]: done;
//             time source [stream]: clk;
//             scalars [static]: c;
//             call state [memory]: issued, got, words, erank, ebest, trips, now, busy
// Parameters: KCFG (the d_qkv and d_anorm ports)
template <typename CMD, typename DONE, typename CLK>
static void seq_drain(const seq_scal &c, CMD &cmd, DONE &done, CLK &clk,
                      u32 issued[SQ_N_DONE], uint8_t got[SQ_N_DONE], u64 words[SQ_N_WORDS],
                      uint16_t &erank, seq_first &ebest, u64 &trips, clk_t &now,
                      sq_acc_t busy[SQ_N_DONE]) {
  bus_t w = 0;
  w(127, 0) = seq_end_word(c);
  w(7, 0) = SQ_OP_DRAIN;
  w(63, 32) = 0;
  w(127, 96) = c.attn_frames;
  w(135, 128) = SQ_CP_QKV;
  cmd.write(w);
  w(135, 128) = SQ_CP_ANORM;
  cmd.write(w);
  issued[SQ_DP_QKV]++;
  issued[SQ_DP_ANORM]++;
  const span_t t_dr = (span_t)now;
  uint8_t n = 0;
drain_wait:
  while (n < 2) {
    const bus_t t = done.read();
    const uint8_t sel = t(135, 128);
    trips++;
    if (sel == SQ_DP_QKV || sel == SQ_DP_ANORM) {
      n++;  // a DRAIN token (their END is not written yet)
      seq_sync(clk, now);
      busy[sel] = busy[sel] + (span_t)((span_t)now - t_dr);
    } else if ((uint8_t)t(87, 80) == PH_END) {  // a count-terminated unit's END token
      seq_end_tok(t, sel, got[sel], issued, words, erank, ebest);
      got[sel]++;
    }
  }
}

// Stage:      seq_task
// Function:   The call: the scalar check (1) and the count validation (7) before any
//             command; then for every step every phase (seq_phase) with the progress word
//             after each; the refusal rule: the first refusal is kept and the call runs to
//             its end, EMBED fed 0 after it (and in forced mode; a fed-back token at or
//             above VOCAB is refusal 7 of unit 0); then END and the stat words. Time
//             (seq_sync where a stretch without reads came before): t_call at the start; t
//             again after the checks, from which the first phase counts (the checks are
//             outside every phase); a phase's cycles from the previous phase's end to its
//             own, summed per phase kind; t_end after the last END token.
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    the call
// Loops:      init_issued: II=1; init_words: II=1; step_loop: II=none (one step a trip);
//             phase_idx: II=none (one phase a trip, seq_phase inside)
// Interfaces: the nine scalar arguments n_steps, pos0, tok0, mode, probe, eos,
//             attn_frames, attn_dense, kv_cap, hq_f0..3; the command bus cmd (written), the done bus done
//             (read), the stat stream stat (written); the time source clk (read, never
//             blocking) and its stop stream clk_stop (one word at the call's end)
// Parameters: KCFG (the table), DEFECT
template <typename CMD, typename DONE, typename STAT, typename CLK, typename STOP>
static void seq_task(u32 n_steps, u32 pos0, u32 tok0, u32 mode, u32 probe, u32 eos,
                     u32 attn_frames, u32 attn_dense, u32 kv_cap, u32 hq_f0, u32 hq_f1,
                     u32 hq_f2, u32 hq_f3, CMD &cmd, DONE &done, STAT &stat, CLK &clk,
                     STOP &clk_stop) {
  clk_t now = 0;
  seq_sync(clk, now);
  const clk_t t_call = now;
  clk_t t_prev = now;
  sq_acc_t ph_clk[6] = {0, 0, 0, 0, 0, 0}, busy[SQ_N_DONE];
  span_t bstart[SQ_N_DONE];
  SQ_LUTRAM(busy)
  SQ_LUTRAM(bstart)
  const seq_scal c = {n_steps, pos0,  tok0,       mode,       probe,
                      eos,     attn_frames, attn_dense, kv_cap, {hq_f0, hq_f1, hq_f2, hq_f3}};
  seq_first first = {false, 0, 0, 0, 0, 0};
  u32 issued[SQ_N_DONE], steps_done = 0, token = c.tok0;
  u64 words[SQ_N_WORDS], progress = 0, trips = 0, ph_trips[6] = {0, 0, 0, 0, 0, 0};
  uint8_t got[SQ_N_DONE];
  SQ_REGS(got)
  SQ_REGS(issued)
  uint16_t erank = NO_RANK;
  seq_first eb = {false, 0, 0, 0, 0, 0};
  bus_t hold_t = 0;  // the done-bus register (seq_phase): carried from phase to phase
  bool held = false;
init_issued:
  for (uint8_t p = 0; p < SQ_N_DONE; p++) {
    issued[p] = 0;
    got[p] = 0;
    busy[p] = 0;
    bstart[p] = 0;
  }
init_words:
  for (uint16_t i = 0; i < SQ_N_WORDS; i++) words[i] = 0;
  if (!seq_scalars_ok(c)) first = {true, ST_SCALARS, 0, 0, 0, 0};
  else if (!seq_validate(c)) first = {true, ST_REFUSED, 0, 0, 0, 0};
  const bool run = !first.set;
  seq_sync(clk, now);  // the checks took a stretch without clock reads
  t_prev = now;
  if (!run) seq_drain(c, cmd, done, clk, issued, got, words, erank, eb, trips, now, busy);
step_loop:
  for (u32 s = 0; run && s < c.n_steps; s++) {
    u32 tok = (s == 0 || !first.set) ? token : (u32)0;
    if (c.mode & 4) {
      tok = 0;
    } else if (tok >= SQ_VOCAB) {
      if (!first.set) {
        first = {true, ST_REFUSED, 0, 0, PH_EMBED, s};
        steps_done = s;
      }
      tok = 0;
    }
  phase_idx:
    for (uint16_t pi = 0; pi < 4 * SQ_L + 2; pi++) {
      if (DEFECT == 3 && first.set) break;  // planted: the contract's text (hangs engines)
      uint8_t ph, ly;
      seq_phase_of(pi, ph, ly);
      seq_first best = {false, 0, 0, 0, 0, 0};
      u64 t0 = trips;
      seq_phase(ph, ly, s, tok, seq_policy_flags(first.set), c, cmd, done, clk, issued, got,
                words, erank, eb, hold_t, held, best, token, trips, now, bstart, busy);
      ph_trips[ph] += trips - t0;
      ph_clk[ph] = ph_clk[ph] + (sq_acc_t)(clk_t)(now - t_prev);
      t_prev = now;
      if (best.set && !first.set) {
        first = best;
        steps_done = s;
      }
      progress = 0;
      progress(31, 0) = s;
      progress(39, 32) = ly;
      progress(47, 40) = ph;
      stat_t pw = 0;
      pw(63, 0) = progress;
      pw(79, 64) = 3;
      stat.write(pw);
    }
  }
  if (run && !first.set) steps_done = c.n_steps;
  seq_end(c, cmd, done, clk, issued, got, words, erank, eb, hold_t, held, trips, now);
  seq_sync(clk, now);  // end_loop's reads block: the time after the last END token
  const clk_t t_end = now;
  if (eb.set && !first.set) first = eb;
  seq_final(stat, clk, clk_stop, c, first, steps_done, progress, trips, ph_trips, t_call, t_end,
            ph_clk, busy, now, words);
}
#endif
