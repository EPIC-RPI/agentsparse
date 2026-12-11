// dk_seq: the decode kernel's sequencer (kernel contract 2.1, 2.3, 3.2, 3.9). For a call
// of n_steps it writes, step by step and phase by phase, the commands of the command table
// (gen/seq_table.h, generated from model/seq_table.py) on the units' command streams, takes
// every done token back, checks it, keeps the call's first refusal, feeds each step's
// argmax to the next EMBED, ends every unit with END and writes the stat words to the stat
// stream. Portable core: plain C++ and the package's hls_compat.h (rules H1-H3).
#ifndef DK_SEQ_H
#define DK_SEQ_H
#ifndef HLS_UINT  // a TAPA build defines the compatibility macros itself (hw/tapa/dk_kernel.cpp)
#include "hls_compat.h"
#endif
#include "seq_table.h"

// Structure and rate, not tuning: what Vitis HLS needs to build the loops as the walkthrough
// describes them, written in the core as macros that are pragmas under Vitis HLS (this
// study's flow and TAPA's compile of the kernel's graph alike: TAPA reads no directives
// file) and empty under g++ (the pattern of dk-elem's dk_words.h).
//   SQ_PIPELINE(ii)  the enclosing loop pipelined at interval ii, stall style
//   SQ_REGS(v)       a small array as registers (a trip reads all of them)
//   SQ_LUTRAM(v)     a small array as a LUT RAM (one read and one write a trip)
//   SQ_INLINE()      the enclosing function inlined into its caller
//   SQ_NOPIPE()      the enclosing loop as a plain state machine (no pipeline)
#define SQ_PRAGMA_(x) _Pragma(#x)
#define SQ_PRAGMA(x) SQ_PRAGMA_(x)
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_)
#define SQ_PIPELINE(ii) SQ_PRAGMA(HLS pipeline II = ii style = stp)
#define SQ_NOPIPE() SQ_PRAGMA(HLS pipeline off)
#define SQ_REGS(v) SQ_PRAGMA(HLS array_partition variable = v type = complete)
#define SQ_LUTRAM(v) SQ_PRAGMA(HLS bind_storage variable = v type = ram_2p impl = lutram)
#define SQ_INLINE() SQ_PRAGMA(HLS inline)
#else
#define SQ_PIPELINE(ii)
#define SQ_NOPIPE()
#define SQ_REGS(v)
#define SQ_LUTRAM(v)
#define SQ_INLINE()
#endif

typedef HLS_UINT(128) cmd_t;   // S1 command word
typedef HLS_UINT(128) done_t;  // S2 done token
typedef HLS_UINT(128) stat_t;  // [63:0] value, [79:64] stat word, [80] last write of the call
typedef HLS_UINT(136) bus_t;   // [127:0] a command or a done token, [135:128] its port
typedef HLS_UINT(32) u32;
typedef HLS_UINT(64) u64;
typedef HLS_UINT(8) clk_stop_t;  // the one word that ends K_seq_clk at the call's end
// The sequencer's clock state, as narrow as its uses allow (area): a time 48 bits
// (10 days at 300 MHz; K_seq_clk's 64-bit count truncated on read); a busy span's start 32
// bits (a span ends within its phase: 14 s at 300 MHz); a total (busy per port, cycles per
// phase kind) 40 bits, wrapping after 2^40 cycles, about an hour at 300 MHz.
typedef HLS_UINT(48) clk_t;
typedef HLS_UINT(32) span_t;
typedef HLS_UINT(40) sq_acc_t;

// The time source of a bench without K_seq_clk (the C testbench's top takes real streams;
// the threaded software kernel and the stand-in TAPA graph take this): `now` is the number of
// reads so far, so the clock words count the sequencer's clock reads there; the stop word
// goes nowhere. One object is both the `now` stream and the stop stream.
struct seq_trip_clock {
  u64 n;
  seq_trip_clock() : n(0) {}
  bool empty() { return false; }
  u64 read() { return n++; }
  void write(const clk_stop_t &) {}
};
#define SQ_CLK_DRAIN 32  // trips of non-blocking reads after the stop word (seq_final)
#define SQ_CLK_SYNC 16   // the most trips of each of seq_sync's two loops

#define OP_END 0xFF
#define PH_EMBED 0
#define PH_HEAD 5
#define PH_END 15
#define ST_SCALARS 1
#define ST_ORDER 4
#define ST_REFUSED 7
#define ST_FRAME 8
#define ST_KVREAD 9
#define UNIT_RMUX 13
#define QD 8          // commands a done port may have outstanding in one phase
#define NO_RANK 0xFFFF

struct seq_scal {
  u32 n_steps, pos0, tok0, mode, probe, eos, attn_frames, attn_dense, kv_cap;
  u32 hq_f[4];  // HADQ: layer l's F is byte l % 4 of hq_f[l / 4] (contract 2.1)
};

// The call's first refusal (stat word 1) and, during a phase, the phase's best candidate.
struct seq_first {
  bool set;
  uint8_t code, unit, layer, phase;
  u32 step;
};

// Stage:      seq_scalars_ok
// Function:   The scalar checks of contract 2.1 (status 1 when false): n_steps from 1 to the
//             most its probe level allows (SQ_STEPS_MAX: 65,535 without probes, with them
//             the kernel's dk_pack.probed_steps_max: 512, or fewer where the dump's room
//             holds fewer records), pos0 + n_steps within the rotary table, tok0 below
//             VOCAB unless forced, mode bits 31:3 zero, probe at most 2, attn_frames equal to
//             n_steps L N_KV / E, attn_dense equal to 1 - mode.SPARSE, pos0 + n_steps at
//             most kv_cap (the call's last token inside every K/V image).
// Golden:     model/dk_seq.py::check_scalars
// Latency:    combinational
// Interfaces: scalars [static]: c;
//             accepted [level]: return
// Parameters: KCFG (MAX_POS, VOCAB, frames a step)
static inline bool seq_scalars_ok(const seq_scal &c) {
  const bool forced = (c.mode & 4) != 0;
  const bool sparse = (c.mode & 1) != 0;
  const uint8_t lvl = c.probe > 2 ? (uint8_t)2 : (uint8_t)c.probe;
  return c.n_steps != 0 && c.n_steps <= SQ_STEPS_MAX[lvl] &&
         (u64)c.pos0 + (u64)c.n_steps <= (u64)SQ_MAX_POS && (forced || c.tok0 < SQ_VOCAB) &&
         (c.mode >> 3) == 0 && c.probe <= 2 &&
         (u64)c.attn_frames == (u64)c.n_steps * SQ_FRAMES_PER_STEP &&
         c.attn_dense == (sparse ? 0 : 1) && (u64)c.pos0 + (u64)c.n_steps <= (u64)c.kv_cap;
}

// Stage:      seq_arg
// Function:   One argument of a table row (model/seq_table.py): a constant, v + layer, the
//             gain row 2 layer + v, the weight base v + layer LAYER_BEATS, the position
//             pos0 + s, the step's token, or v with the layer's HADQ shift F in bits 15:8.
// Golden:     model/dk_seq.py::arg_value
// Latency:    combinational
// Interfaces: row argument [static]: kind, v;
//             call state [static]: s, ly, pos0, tok;
//             value [level]: return
// Parameters: KCFG (beats a layer)
static inline u32 seq_arg(uint8_t kind, u32 v, u32 s, uint8_t ly, u32 pos0, u32 tok,
                          const u32 hq_f[4]) {
  u32 a = v;
  if (kind == SQ_K_LAYER) a = v + ly;
  if (kind == SQ_K_GAIN) a = v + 2 * (u32)ly;
  if (kind == SQ_K_WBASE) a = v + (u32)ly * (u32)SQ_LAYER_BEATS;
  if (kind == SQ_K_POS) a = pos0 + s + v;
  if (kind == SQ_K_TOKEN) a = tok;
  if (kind == SQ_K_HQF) a = v | ((hq_f[(ly >> 2) & 3] >> (8 * (ly & 3))) & 0xFF) << 8;
  return a;
}

// Stage:      seq_row_ok
// Function:   Whether row r's two arguments are in the receiving unit's range: a constant
//             one by its generated bit, a varying one by [lo, hi], a multiple of a power of
//             two (mask) and, for arg1, a power of two when the row asks.
// Golden:     model/dk_seq.py::arg_ok
// Latency:    combinational
// Interfaces: row and arguments [static]: r, a0, a1;
//             accepted [level]: return
// Parameters: KCFG (the rows' ranges)
static inline bool seq_row_ok(uint8_t r, u32 a0, u32 a1) {
  const bool v0 = a0 >= SQ_R_LO0[r] && a0 <= SQ_R_HI0[r] && (a0 & SQ_R_MK0[r]) == 0;
  const bool v1 = a1 >= SQ_R_LO1[r] && a1 <= SQ_R_HI1[r] && (a1 & SQ_R_MK1[r]) == 0 &&
                  (SQ_R_P21[r] == 0 || (a1 & (a1 - 1)) == 0);
  return ((SQ_R_OKC[r] & 1) != 0 || v0) && ((SQ_R_OKC[r] & 2) != 0 || v1);
}

// Stage:      seq_phase_of
// Function:   Phase index pi of a step (0 EMBED, then ATTN OPROJ MLP DOWN per layer, then
//             HEAD) to its kind and layer (EMBED 0, HEAD L).
// Golden:     model/seq_table.py::step_phases
// Latency:    combinational
// Interfaces: index [static]: pi;
//             kind and layer [level]: ph, ly
// Parameters: KCFG (L)
static inline void seq_phase_of(uint16_t pi, uint8_t &ph, uint8_t &ly) {
  const uint16_t last = 4 * SQ_L + 1;
  ph = pi == 0 ? (uint8_t)PH_EMBED : pi == last ? (uint8_t)PH_HEAD : (uint8_t)(1 + (pi - 1) % 4);
  ly = pi == 0 ? (uint8_t)0 : pi == last ? (uint8_t)SQ_L : (uint8_t)((pi - 1) / 4);
}

// Stage:      seq_validate
// Function:   The check before the first command (contract 3.9, "the sequencer validates
//             every count"): every row of every phase of a step, at steps 0 and n - 1 and at
//             tokens 0 and VOCAB - 1, in its unit's range. False: status 7, unit 0.
// Golden:     model/dk_seq.py::validate
// Latency:    (4 L + 2) phases x their rows x 4 trips
// Loops:      val_phase: II=none (once a call); val_row: II=none; val_ext: II=1
// Interfaces: scalars [static]: c;
//             accepted [level]: return
// Parameters: KCFG (the table)
static bool seq_validate(const seq_scal &c) {
  bool ok = true;
val_phase:
  for (uint16_t pi = 0; pi < 4 * SQ_L + 2; pi++) {
    uint8_t ph, ly;
    seq_phase_of(pi, ph, ly);
  val_row:
    for (uint8_t r = SQ_PH_FIRST[ph]; r < SQ_PH_LAST[ph]; r++) {
    val_ext:
      for (uint8_t e = 0; e < 4; e++) {
        const u32 s = (e & 1) ? (u32)(c.n_steps - 1) : (u32)0;
        const u32 tok = (e & 2) ? (u32)(SQ_VOCAB - 1) : (u32)0;
        const u32 a0 = seq_arg(SQ_R_A0K[r], SQ_R_A0V[r], s, ly, c.pos0, tok, c.hq_f);
        const u32 a1 = seq_arg(SQ_R_A1K[r], SQ_R_A1V[r], s, ly, c.pos0, tok, c.hq_f);
        ok = ok && seq_row_ok(r, a0, a1);
      }
    }
  }
  return ok;
}

// Stage:      seq_policy_flags
// Function:   The error policy, in one place (the kernel contract's 3.9 is being revised):
//             the flag bits added to every command written after the call's first
//             refusal. POLICY 0: none (the call runs to its end, EMBED fed 0); POLICY 1:
//             VOID (bit 4), so that a unit does no work and no memory access for it.
// Golden:     model/dk_seq.py::policy_flags
// Latency:    combinational
// Interfaces: refused so far [static]: refused;
//             flag bits [level]: return
// Parameters: POLICY
static inline uint8_t seq_policy_flags(bool refused) {
  return (POLICY == 1 && refused) ? (uint8_t)0x10 : (uint8_t)0;
}

// Stage:      seq_word
// Function:   The S1 word of row r at (phase, layer, step): opcode, phase, layer, flags
//             (PROBE when the row's probe level is reached; A4, SPARSE, FORCED from mode),
//             step, arg0, arg1 (contract 3.2); plus the error policy's bits (extra).
// Golden:     model/dk_seq.py::phase_cmds
// Latency:    combinational
// Interfaces: row and place [static]: r, ph, ly, s, a0, a1;
//             scalars and policy flags [static]: c, extra;
//             word [level]: return
// Parameters: none
static inline cmd_t seq_word(uint8_t r, uint8_t ph, uint8_t ly, u32 s, u32 a0, u32 a1,
                             const seq_scal &c, uint8_t extra) {
  uint8_t fl = extra;
  if (SQ_R_PFLAG[r] != 0 && c.probe >= SQ_R_PFLAG[r]) fl |= 1;
  if (c.mode & 2) fl |= 2;
  if (c.mode & 1) fl |= 4;
  if (c.mode & 4) fl |= 8;
  cmd_t w = 0;
  w(7, 0) = SQ_R_OP[r];
  w(15, 8) = ph;
  w(23, 16) = ly;
  w(31, 24) = fl;
  w(63, 32) = s;
  w(95, 64) = a0;
  w(127, 96) = a1;
  return w;
}

// Stage:      seq_end_word
// Function:   The END command (opcode 0xFF, phase 15, layer 0, step n_steps, the mode flags).
// Golden:     model/dk_seq.py::end_word
// Latency:    combinational
// Interfaces: scalars [static]: c;
//             word [level]: return
// Parameters: none
static inline cmd_t seq_end_word(const seq_scal &c) {
  cmd_t w = 0;
  uint8_t fl = 0;
  if (c.mode & 2) fl |= 2;
  if (c.mode & 1) fl |= 4;
  if (c.mode & 4) fl |= 8;
  w(7, 0) = OP_END;
  w(15, 8) = PH_END;
  w(31, 24) = fl;
  w(63, 32) = c.n_steps;
  return w;
}

// Stage:      seq_token_code
// Function:   The status a done token gives against what was expected of it: 4 when its
//             unit, phase, layer (unless at END) or inst is not the command's, else its own
//             status field.
// Golden:     model/dk_seq.py::token_code
// Latency:    combinational
// Interfaces: token [static]: t;
//             expected [static]: dp, uid, ph, ly, k, check_layer;
//             code [level]: return
// Parameters: KCFG (the done ports)
static inline uint8_t seq_token_code(const done_t &t, uint8_t dp, uint8_t uid, uint8_t ph,
                                     uint8_t ly, uint8_t k, bool check_layer) {
  const bool bad = (uint8_t)t(71, 64) != uid || (uint8_t)t(87, 80) != ph ||
                   (check_layer && (uint8_t)t(95, 88) != ly) ||
                   (uint8_t)t(103, 96) != SQ_EXP_INST[(uint16_t)dp * SQ_KMAX + k];
  return bad ? (uint8_t)ST_ORDER : (uint8_t)t(79, 72);
}

#include "dk_seq_loop.h"
#endif
