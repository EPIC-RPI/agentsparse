// Stream words and command handling shared by the decode kernel's memory tasks (kernel
// contract decode-kernel/contract.md 2.2, 2.3, 3.2, 3.9). Portable core: plain C++,
// no vendor header, no pragma (rules H1-H3).
//
// Every task here is written once, as a template over its stream types, and compiled two
// ways: as a Vitis HLS top on hls::stream ports (hw/hls/<task>.cpp, the package's flow:
// C simulation, csynth, Vivado) and as a TAPA task (tapa/dk_mem_tasks.h), whose memory
// channels are the five streams of a tapa::async_mmap. The templates use only blocking
// read() / write() and the non-blocking NB_READ / NB_WRITE below. A memory channel carries a
// beat index (TAPA adds the buffer's base and multiplies by 32 bytes); its responses come
// back in request order. In a loop that must run at one trip a cycle, an address goes out
// with the non-blocking NB_WRITE (hls::stream write_nb, TAPA try_write) and a word moves
// from an input to an output in one branch guarded by the input's empty() and the output's
// full(). Two forms Vitis HLS 2023.2 pipelines at II = 2 instead (measured on w_rd under
// TAPA, the study's design log): full() followed by a blocking write on the same channel, and a skid
// register whose refill waits on the previous trip's non-blocking write.
#ifndef MEM_WORDS_H
#define MEM_WORDS_H
#ifndef HLS_UINT
#include "hls_compat.h"
#endif
#include "params.h"

// Structure, not tuning (like the package's HLS_UNROLL): every loop that streams a beat a
// cycle is pipelined at II = 1, and a small order queue is registers. Written as pragmas
// in the core because TAPA, the kernel's flow, reads no directives.tcl; empty under g++.
#define DK_PRAGMA(x) _Pragma(#x)
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_)
#define DK_PIPELINE() DK_PRAGMA(HLS pipeline II = 1)
#define DK_PARTITION(v) DK_PRAGMA(HLS array_partition variable = v complete)
#define DK_INLINE() DK_PRAGMA(HLS inline)  // a task core inlined into its TAPA task (T7)
#define DK_PIPELINE_OFF() DK_PRAGMA(HLS pipeline off)  // a loop over requests (a project note)
#else
#define DK_PIPELINE_OFF()
#define DK_INLINE()
#define DK_PIPELINE()
#define DK_PARTITION(v)
#endif
#ifndef NB_READ
#define NB_READ(s, v) (s).read_nb(v)    // true when a word was read into v
#define NB_WRITE(s, v) (s).write_nb(v)  // true when v was written
#endif

namespace dkm {  // this study's names, includable beside another study's

typedef HLS_UINT(128) cmd_t;   // S1 command
typedef HLS_UINT(128) done_t;  // S2 done token
typedef HLS_UINT(256) beat_t;  // one 256-bit memory beat
typedef HLS_UINT(257) wbeat_t; // a beat with last at bit 256 (S10 wb_k, S17)
typedef HLS_UINT(64) baddr_t;  // a beat index on a memory channel
typedef HLS_UINT(32) len_t;    // a count from a command
typedef HLS_UINT(8) byte_t;

#define OP_END 0xFF
#define PH_END 15
#define FLAG_PROBE 1
#define FLAG_FORCED 8
#define FLAG_VOID 16  // provisional: flags bit 4 (command-word bit 28); the kernel study's
                      // dk_graph (455e468) proposes "bit 16 of the command word", final in its
                      // next commit: change here only. A void command does no work and no
                      // memory access, reads its input frames to last, writes stubs, answers 0
#define ST_OK 0
#define ST_CONTENT 2   // a content check (kernel contract 3.9, status 2)
#define ST_WRITE 5     // a K/V write response not OKAY
#define ST_REFUSED 7   // a command (or request) refused
#define ST_FRAME 8     // an input frame's last disagrees with the count
#define ST_VOID 0xFE   // internal: a void command (answered 0, no memory access)
#define BEAT_BYTES 32  // bytes of a beat
#define KB4 4096       // the AXI burst boundary

// unit ids of the S2 done token: params.h (model/config.py), one source for C++ and Python

struct cmd_s {
  byte_t opcode, phase, layer, flags;
  len_t step, arg0, arg1;
};

// Stage:      cmd_fields
// Function:   The fields of an S1 command word: [7:0] opcode, [15:8] phase, [23:16] layer,
//             [31:24] flags, [63:32] step, [95:64] arg0, [127:96] arg1.
// Golden:     model/dk_mem.py::cmd_word
// Latency:    combinational
// Interfaces: word [level]: w;
//             fields [level]: return
// Parameters: none
static inline cmd_s cmd_fields(cmd_t w) {
  cmd_s c;
  c.opcode = w(7, 0);
  c.phase = w(15, 8);
  c.layer = w(23, 16);
  c.flags = w(31, 24);
  c.step = w(63, 32);
  c.arg0 = w(95, 64);
  c.arg1 = w(127, 96);
  return c;
}

// Stage:      done_word
// Function:   An S2 done token: [63:0] value, [71:64] unit, [79:72] status, [87:80] phase,
//             [95:88] layer (the counter index at END), [103:96] inst (0).
// Golden:     model/dk_mem.py::done_word
// Latency:    combinational
// Interfaces: token fields [level]: unit, status, phase, layer, value;
//             token [level]: return
// Parameters: none
static inline done_t done_word(byte_t unit, byte_t status, byte_t phase, byte_t layer,
                               HLS_UINT(64) value) {
  done_t d = 0;
  d(63, 0) = value;
  d(71, 64) = unit;
  d(79, 72) = status;
  d(87, 80) = phase;
  d(95, 88) = layer;
  return d;
}
// A two-entry output buffer (the skid buffer of a registered stream stage): words enter
// it from an input in one cycle and leave it to the output in a later one, so no path
// runs from an input FIFO through the task to an output FIFO in one cycle, and whether a
// word enters depends only on the buffer's fill at the start of the cycle (never on this
// cycle's write: that form pipelines at II = 2). Full rate: one word in and one out a
// cycle.
template <class T>
struct skid2_s {
  T d0, d1;
  bool rd1, wr1;  // the entry read next, written next
  HLS_UINT(2) occ;
};

// Stage:      skid_init
// Function:   An empty two-entry buffer.
// Golden:     model/dk_mem.py::w_rd_job
// Latency:    combinational
// Interfaces: buffer [level]: k
// Parameters: none
template <class T>
static inline void skid_init(skid2_s<T> &k) {
  k.d0 = 0;
  k.d1 = 0;
  k.rd1 = false;
  k.wr1 = false;
  k.occ = 0;
}

// Stage:      skid_pop
// Function:   Offers the oldest word to the output (non-blocking) when the buffer held one
//             at the start of the cycle; true when it was taken.
// Golden:     model/dk_mem.py::w_rd_job
// Latency:    combinational (one trip of the caller's loop)
// Interfaces: output [stream]: out;
//             buffer [level]: k, occ0
// Parameters: none
template <class T, class OUT>
static inline bool skid_pop(OUT &out, skid2_s<T> &k, HLS_UINT(2) occ0) {
  if (occ0 == 0) return false;
  if (!NB_WRITE(out, k.rd1 ? k.d1 : k.d0)) return false;
  k.rd1 = !k.rd1;
  return true;
}

// Stage:      skid_push
// Function:   Stores a word in the buffer's next entry (the caller checked occ0 < 2).
// Golden:     model/dk_mem.py::w_rd_job
// Latency:    combinational
// Interfaces: buffer [level]: k, w
// Parameters: none
template <class T>
static inline void skid_push(skid2_s<T> &k, const T &w) {
  if (k.wr1) k.d1 = w;
  else k.d0 = w;
  k.wr1 = !k.wr1;
}
}  // namespace dkm
#endif
