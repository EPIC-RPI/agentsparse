// Stream words of the element tasks (kernel contract decode-kernel/contract.md 3.2)
// and the command / done handling every task shares. Portable core: plain C++ and the
// package's hls_compat.h, no vendor header, no pragma (rules H1-H3).
#ifndef DK_WORDS_H
#define DK_WORDS_H
#ifndef HLS_UINT  // a TAPA build defines the compatibility macros itself (tapa/dk_elem_tasks.h)
#include "hls_compat.h"
#endif
#include "params.h"

// Structure and rate, not tuning (like the package's HLS_UNROLL): what makes a loop take a
// word a cycle is written in the core, as macros that are pragmas under Vitis HLS (the
// flow's Vitis tops and TAPA's compile of the kernel's graph alike: TAPA reads no
// directives file, so a rate set in directives.tcl was not the rate the kernel's flow
// built; a review, the pattern of dk-mem) and empty under g++.
//   DK_PIPELINE()      the enclosing loop at II = 1, stall style (a free-running pipeline's
//                      generated helpers do not pass the flow's lint: a framework limitation noted by the study)
//   DK_PIPELINE_REC()  the enclosing loop pipelined at the interval its recurrence allows
//   DK_NOPIPE()        the enclosing loop never pipelined (a command loop: a project note's rule)
//   DK_BANK(v)         a vector store banked by lane: a word is one access a bank
//   DK_REGS(v)         a small array as registers
//   DK_DEP2(v)         v is read again two trips after it is written, at the earliest
//   DK_DEPN(v, n)      v is read again n trips after it is written, exactly (a recurrence
//                      spread over n trips)
//   DK_INDEP(v)        no trip reads or writes an element of v another trip writes
//   DK_ROWS(v)         a two-dimensional array as one small memory a row
//   DK_DSP3(v)         the product v in DSPs with three cycles of latency
//   DK_DATAFLOW()      the enclosing function's calls as processes joined by streams
//   DK_REG_FN()        the enclosing function is one register (latency 1, never inlined:
//                      the tool's own register function, written out; dk_reg in dk_fp.h)
//   DK_FIFO4(v)        a dataflow channel four words deep
#define DK_PRAGMA_(x) _Pragma(#x)
#define DK_PRAGMA(x) DK_PRAGMA_(x)
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_)
#define DK_PIPELINE() DK_PRAGMA(HLS pipeline II = 1 style = stp)
#define DK_PIPELINE_REC() DK_PRAGMA(HLS pipeline style = stp)
#define DK_NOPIPE() DK_PRAGMA(HLS pipeline off)
#define DK_BANK(v) DK_PRAGMA(HLS array_partition variable = v type = cyclic factor = W_E)
#define DK_REGS(v) DK_PRAGMA(HLS array_partition variable = v type = complete dim = 0)
#define DK_DEP2(v) DK_PRAGMA(HLS dependence variable = v type = inter dependent = true distance = 2)
#define DK_DEPN(v, n) DK_PRAGMA(HLS dependence variable = v type = inter dependent = true distance = n)
#define DK_INDEP(v) DK_PRAGMA(HLS dependence variable = v type = inter dependent = false)
#define DK_ROWS(v) DK_PRAGMA(HLS array_partition variable = v type = complete dim = 1)
#define DK_DSP3(v) DK_PRAGMA(HLS bind_op variable = v op = mul impl = dsp latency = 3)
#define DK_DATAFLOW() DK_PRAGMA(HLS dataflow)
#define DK_REG_FN() \
  DK_PRAGMA(HLS pipeline II = 1) DK_PRAGMA(HLS latency min = 1 max = 1) DK_PRAGMA(HLS inline off)
#define DK_FIFO4(v) DK_PRAGMA(HLS stream variable = v depth = 4 type = fifo)
#else
#define DK_PIPELINE()
#define DK_PIPELINE_REC()
#define DK_NOPIPE()
#define DK_BANK(v)
#define DK_REGS(v)
#define DK_DEP2(v)
#define DK_DEPN(v, n)
#define DK_INDEP(v)
#define DK_ROWS(v)
#define DK_DSP3(v)
#define DK_DATAFLOW()
#define DK_REG_FN()
#define DK_FIFO4(v)
#endif

#define VEC_W (32 * W_E)  // data bits of a vector word: W_E binary32 lanes, last above them
#define XQ_W 256          // S8 xq data bits (header or 32 codes), last at bit 256
#define ACC_LAST 128      // S11 acc: last at bit 128

typedef HLS_UINT(32) fb_t;         // binary32 bits
typedef HLS_UINT(128) cmd_t;       // S1 command
typedef HLS_UINT(128) done_t;      // S2 done token
typedef HLS_UINT(VEC_W + 1) vec_t; // S4-S7, S12-S16: W_E lanes, last at bit VEC_W
typedef HLS_UINT(XQ_W + 1) xq_t;   // S8 (and S30 pr_tap)
typedef HLS_UINT(64) xs_t;         // S9
typedef HLS_UINT(129) acc_t;       // S11
typedef HLS_UINT(256) tok_t;       // S32 pr_tok
typedef HLS_UINT(32) len_t;        // a count from a command
typedef HLS_UINT(8) byte_t;

#define OP_END 0xFF
#define PH_END 15
#define FLAG_PROBE 1
#define FLAG_A4 2
#define FLAG_VOID 16  // a void command (kernel contract 3.9 rule 5): frames read, stubs written, 0
#define ST_OK 0
#define ST_NONFINITE 3  // kernel contract 3.9
#define ST_REFUSED 7    // a command refused: its input frames read to last and dropped, a stub
                        // on every output frame (the study's design log, frames whatever the status)
#define ST_FRAME 8      // an input frame's last is not on the word the count implies

struct cmd_s {
  byte_t opcode, phase, layer, flags;
  len_t step, arg0, arg1;
};

// Stage:      cmd_fields
// Function:   The fields of an S1 command word: [7:0] opcode, [15:8] phase, [23:16] layer,
//             [31:24] flags, [63:32] step, [95:64] arg0, [127:96] arg1.
// Golden:     model/dk_elem.py::cmd_fields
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
// Function:   The S2 done token of a command: [63:0] value, [71:64] unit, [79:72] status,
//             [87:80] phase, [95:88] layer (the counter index at END), [103:96] inst (0).
// Golden:     model/dk_elem.py::done_word
// Latency:    combinational
// Interfaces: command [level]: c;
//             token fields [level]: unit, status, value;
//             token [level]: return
// Parameters: none
static inline done_t done_word(const cmd_s &c, byte_t unit, byte_t status,
                               HLS_UINT(64) value) {
  done_t d = 0;
  d(63, 0) = value;
  d(71, 64) = unit;
  d(79, 72) = status;
  d(87, 80) = c.phase;
  d(95, 88) = c.layer;
  return d;
}

// Stage:      status_of
// Function:   A command's status: a framing error (8) before a non-finite result (3).
// Golden:     model/dk_elem.py::norm_task
// Latency:    combinational
// Interfaces: flags [level]: frame_err, bad;
//             status [level]: return
// Parameters: none
static inline byte_t status_of(bool frame_err, bool bad) {
  return frame_err ? (byte_t)ST_FRAME : bad ? (byte_t)ST_NONFINITE : (byte_t)ST_OK;
}

// Stage:      lane_get
// Function:   Lane l (binary32 bits) of a vector word.
// Golden:     model/dk_elem.py::vec_lanes
// Latency:    combinational (l is a constant in every unrolled caller)
// Interfaces: word [level]: w, l;
//             lane [level]: return
// Parameters: W_E
static inline fb_t lane_get(const vec_t &w, uint8_t l) {
  return w(32 * l + 31, 32 * l);
}

// Stage:      vec_last
// Function:   The last bit of a vector word (bit 32 W_E).
// Golden:     model/dk_elem.py::vec_lanes
// Latency:    combinational
// Interfaces: word [level]: w;
//             last [level]: return
// Parameters: W_E
static inline bool vec_last(const vec_t &w) {
  return w[VEC_W] == 1;
}
// Stage:      stub_vec
// Function:   The stub word of a vector stream: every data bit 1 (each lane a NaN) and
//             last set (kernel contract 3.9, point 9). A frame whose last word is this
//             word is a stub whatever its length: the one-word frame of a command that
//             does no work, or the word a streaming task ends its frame with when its
//             status is not 0.
// Golden:     model/dk_elem.py::stub
// Latency:    combinational
// Interfaces: word [level]: return
// Parameters: W_E
static inline vec_t stub_vec() {
  return ~(vec_t)0;
}

// Stage:      vec_stub
// Function:   Whether a vector word is the stub word (last set and every lane
//             0xFFFFFFFF): tested on the word that carries last, it makes the frame a stub
//             input (status 8) at any length.
// Golden:     model/dk_elem.py::marked
// Latency:    combinational
// Interfaces: word [level]: w;
//             stub [level]: return
// Parameters: W_E
static inline bool vec_stub(const vec_t &w) {
  return w == stub_vec();
}

// Stage:      frame_bad
// Function:   Whether an input frame was framed wrong: its last on word at, where the
//             count implies word words - 1 (at = words when the count's words came
//             without last and the rest was drained).
// Golden:     model/dk_elem.py::norm_task
// Latency:    combinational
// Interfaces: positions [level]: at, words;
//             wrong [level]: return
// Parameters: none
static inline bool frame_bad(len_t at, len_t words) {
  return at != words - 1;
}

// Stage:      drain_vec
// Function:   Reads and drops a vector stream's words up to and including the one with
//             last: the frame of a refused command, or the words of a frame beyond its
//             count (every read ends a frame at last; the study's design log).
// Golden:     model/dk_elem.py::norm_task
// Latency:    the words of the frame, each in one cycle (the word with last included)
// Loops:      drain_v: II=1 (one read a trip, not pipelined by a directive)
// Interfaces: frame [stream]: s
// Parameters: W_E
template <typename S>
static void drain_vec(S &s) {
drain_v:
  for (;;) {
    const vec_t w = s.read();
    if (vec_last(w)) break;
  }
}

// Stage:      drain_chk
// Function:   drain_vec that also judges the frame: true when it is a stub input, its
//             last not on word words - 1 or its last word the stub word (a frame the task
//             does not use but whose status it still owes).
// Golden:     model/dk_elem.py::stub_in
// Latency:    the words of the frame, each in one cycle
// Loops:      drain_c: II=1
// Interfaces: frame [stream]: s;
//             count [static]: words;
//             stub input [level]: return
// Parameters: W_E
template <typename S>
static bool drain_chk(S &s, len_t words) {
  bool bad = false;
drain_c:
  for (len_t wi = 0;; wi++) {
    DK_PIPELINE();
    const vec_t w = s.read();
    if (vec_last(w)) {
      bad = frame_bad(wi, words) || vec_stub(w);
      break;
    }
  }
  return bad;
}

// Stage:      drain_acc
// Function:   Reads and drops S11 acc words up to and including the one with last (a
//             refused SCALE's rows, or rows beyond the count).
// Golden:     model/dk_elem.py::rscale_task
// Latency:    the rows, each in one cycle (the row with last included)
// Loops:      drain_a: II=1 (one read a trip, not pipelined by a directive)
// Interfaces: rows [stream]: s
// Parameters: none
template <typename S>
static void drain_acc(S &s) {
drain_a:
  for (;;) {
    const acc_t w = s.read();
    if (w[ACC_LAST] == 1) break;
  }
}
#endif
