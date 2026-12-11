// The kernel's glue tasks that the kernel contract gives to no study (units.md): the
// command fan-out, the done merge, the stat writer. HLS-style C++ on hls::stream (the
// package's hls_compat.h under Vitis or g++; sim/include/hls_compat.h in the threaded
// software kernel). Words as the kernel contract 3.2 (S1, S2) and dk_seq's stat word.
#ifndef DK_GLUE_H
#define DK_GLUE_H
#ifndef HLS_UINT  // a TAPA build defines the compatibility macros itself (hw/tapa/dk_kernel.cpp)
#include "hls_compat.h"
#endif
#ifndef GL_DEFECT  // planted faults of the glue (0: none; 1: kv_frames_split swaps heads 0, 1)
#define GL_DEFECT 0
#endif
#ifndef GL_NB_READ  // a non-blocking read: hls::stream's here, TAPA's try_read in a TAPA build
#define GL_NB_READ(s, v) (s).read_nb(v)
#endif
#ifndef GL_NB_WRITE  // a non-blocking write: hls::stream's here, TAPA's try_write in a TAPA build
#define GL_NB_WRITE(s, v) (s).write_nb(v)
#endif
// The rate of a loop, in the core (TAPA reads no directives file): a pragma under Vitis HLS
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__) || defined(TAPA_TARGET_DEVICE_)
#define GL_PIPELINE() _Pragma("HLS pipeline II = 1 style = stp")
// GL_NOPIPE(): the enclosing loop as a plain state machine. For every loop here that takes a
// word with a blocking read and passes it on: left to itself Vitis pipelines such a loop in
// the stall style, and a stalled pipeline holds the word it has read until the NEXT word
// arrives. Where the next word depends on this one having left (a command whose done token
// dk_seq waits for), the kernel stops for ever: found in the kernel's co-simulation
// (the study's design log 2026-11-28); the software simulation cannot show it.
#define GL_NOPIPE() _Pragma("HLS pipeline off")
#define GL_REGS_(v) _Pragma(#v)
#define GL_REGS(v) GL_REGS_(HLS array_partition variable = v type = complete)
#else
#define GL_PIPELINE()
#define GL_NOPIPE()
#define GL_REGS(v)
#endif

typedef HLS_UINT(128) g_word_t;  // an S1 command, an S2 done token, a dk_seq stat word

// Stage:      cmd_fan
// Function:   One command stream to N instance streams: every word copied to each, in
//             order; ends after it has copied END (opcode 0xFF). The w_rd[k] STREAM to P
//             weight readers and the kv_app[j] APPEND to N_KV appenders (contract 2.3, "for
//             every k").
// Golden:     model/dk_seq.py::phase_cmds
// Latency:    N cycles a word (one write a cycle)
// Loops:      fan_loop: II=none (one word a trip); fan_out: II=1
// Interfaces: in [stream]: in;
//             out [stream]: out
// Parameters: none
template <int N, typename IN, typename OUT>
static void cmd_fan(IN &in, OUT &out) {
  bool end = false;
fan_loop:
  while (!end) {
    GL_NOPIPE()
    const g_word_t w = in.read();
  fan_out:
    for (int i = 0; i < N; i++) {
      HLS_UNROLL();
      out[i].write(w);
    }
    end = (uint8_t)w(7, 0) == 0xFF;
  }
}

// Stage:      done_mrg
// Function:   N done streams to one: one token from each input in index order a round,
//             its inst field ([103:96]) set to the input's index; ends after END_ROUNDS
//             rounds of END tokens (phase 15). For kv_app[j] only: every instance answers
//             every APPEND and END with exactly one token, so the rounds line up and dk_seq
//             checks inst = k mod N for a command's tokens. S34 and S35, whose inputs send
//             tokens the others do not (an early token, counters on their own counts), use
//             done_scan.
// Golden:     model/dk_seq.py::token_code
// Latency:    one token a cycle
// Loops:      mrg_loop: II=none (one round a trip); mrg_in: II=none
// Interfaces: in [stream]: in;
//             out [stream]: out
// Parameters: none
template <int N, int END_ROUNDS, typename IN, typename OUT>
static void done_mrg(IN &in, OUT &out) {
  int ends = 0;
mrg_loop:
  while (ends < END_ROUNDS) {
    GL_NOPIPE()
    bool all_end = true;
  mrg_in:
    for (int i = 0; i < N; i++) {
      GL_NOPIPE()
      g_word_t t = in[i].read();
      t(103, 96) = i;
      all_end = all_end && (uint8_t)t(87, 80) == 15;
      out.write(t);
    }
    if (all_end) ends++;
  }
}

// Stage:      done_scan
// Function:   N done streams to one, whichever input has a token (non-blocking polls, one
//             input a trip, round robin), its inst field ([103:96]) set to the input's
//             index; an input is done after END_TOKENS END tokens (phase 15), the task when
//             every input is. For S34 (attn_rmux: an early status-9 token on any engine, at
//             any time, then three END counters) and S35 (kv_mem: five END counters):
//             nothing is assumed of the order across inputs; dk_seq places each END token
//             by its own inst and counter fields (a review). Two
//             stages a token, so that no read decision depends on a token read in the same
//             cycle: a trip polls input i (while it is open) into a register; the next
//             trip writes the registered token and counts it. With N = 1 the input is
//             polled every other trip, so its count is settled before the next poll.
// Golden:     model/dk_seq.py::RefSeq.run (end_code)
// Latency:    two trips a token; one token a trip (N = 1: every other trip)
// Loops:      scan_loop: II=1 (one poll and one write a trip)
// Interfaces: in [stream]: in;
//             out [stream]: out
// Parameters: none
template <int N, int END_TOKENS, typename IN, typename OUT>
static void done_scan(IN &in, OUT &out) {
  uint8_t ends[N];
  bool open[N];
  g_word_t d[N];
  GL_REGS(ends)
  GL_REGS(open)
  GL_REGS(d)
scan_init:
  for (int k = 0; k < N; k++) {
    HLS_UNROLL();
    ends[k] = 0;
    open[k] = true;
  }
  int left = N;
  uint8_t i = 0, q = 0;  // the input polled this trip, the registered token's
  bool v = false;  // the register holds input q's token t
  g_word_t t = 0;
scan_loop:
  while (left != 0 || v) {
    GL_PIPELINE()
    const bool was = v;
    const uint8_t wq = q;
    const g_word_t wt = t;
    bool g[N];
    for (int k = 0; k < N; k++) {  // the poll: input i
      HLS_UNROLL();
      g[k] = false;
      d[k] = 0;
      if (k == i && open[k] && !(N == 1 && was)) g[k] = GL_NB_READ(in[k], d[k]);
    }
    v = g[i];
    t = d[i];
    q = i;
    i = i == N - 1 ? (uint8_t)0 : (uint8_t)(i + 1);
    if (was) {  // the registered token: written, counted
      g_word_t o = wt;
      o(103, 96) = wq;
      out.write(o);
      if ((uint8_t)wt(87, 80) == 15) {
        if (ends[wq] + 1 == END_TOKENS) {
          left--;
          open[wq] = false;
        }
        ends[wq]++;
      }
    }
  }
}

// Stage:      clk_count
// Function:   The kernel's time source (the status block's clock words, kernel
//             contract 3.9): a 64-bit count of its own loop's trips, one a
//             cycle from the call's start, offered to dk_seq on `now` by a non-blocking write
//             every trip (a full FIFO skips that value: dk_seq keeps the last it read); ends
//             in the trip that takes a word from `stop` (dk_seq's last act of a call). Every
//             access non-blocking and the loop at II 1: it never stalls, so a count is a
//             cycle count (hang class 1 cannot arise: it holds no word anyone waits for).
// Golden:     none (a clock)
// Latency:    one trip a cycle until the stop word
// Loops:      clk_loop: II=1
// Interfaces: now [stream]: now;
//             stop [stream]: stop
// Parameters: none
template <typename NOW, typename STOP>
static void clk_count(NOW &now, STOP &stop) {
  HLS_UINT(64) n = 0;
  bool end = false;
clk_loop:
  while (!end) {
    GL_PIPELINE()
    HLS_UINT(8) w;
    end = GL_NB_READ(stop, w);
    (void)GL_NB_WRITE(now, n);
    n++;
  }
}

// Stage:      st_wr
// Function:   The stat buffer's writer (contract 3.9; a memory task under C8): each stat
//             word from dk_seq (value [63:0], word [79:64]) stored at its index, until the
//             word flagged last ([80]).
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    one word a cycle
// Loops:      st_loop: II=none (a plain state machine: GL_NOPIPE)
// Interfaces: in [stream]: in;
//             buffer [memory]: mem
// Parameters: none
template <typename IN, typename MEM>
static void st_wr(IN &in, MEM &mem) {
  bool last = false;
st_loop:
  while (!last) {
    GL_NOPIPE()
    const g_word_t w = in.read();
    mem[(uint16_t)w(79, 64)] = (uint64_t)w(63, 0);
    last = w[80] == 1;
  }
}

typedef HLS_UINT(257) g_sbw_t;  // an S43 / S44 word: a 256-bit beat, last at bit 256 (3.10)

// Stage:      st_req_word
// Function:   A small-buffer request header (kernel contract 3.10): [31:0] the byte offset
//             in the buffer, [47:32] beats, [48] write, [49] end of call; last unless a
//             write (its data beats follow on the same stream).
// Golden:     model/dk_seq.py::sb_req_word
// Latency:    combinational
// Interfaces: request [level]: off, beats, write, eoc;
//             word [level]: return
// Parameters: none
static inline g_sbw_t st_req_word(uint32_t off, uint16_t beats, bool write, bool eoc) {
  g_sbw_t w = 0;
  w(31, 0) = off;
  w(47, 32) = beats;
  w[48] = write;
  w[49] = eoc;
  w[256] = !write;
  return w;
}

// Stage:      st_status
// Function:   The status word of the request just sent ([7:0] of the one-word answer to a
//             write), taken by a loop of non-blocking reads. The loop is the point: a
//             blocking read written after the request's writes in straight-line code has no
//             dependence on them (two streams), and Vitis may schedule it in the write's
//             state or before it; the task then waits for an answer to a request it has not
//             sent (dk-qkv's ack reads, dk-mem's p_frame_sb: found in
//             co-simulation only). A loop entered after the writes is a region of its own.
// Golden:     model/dk_seq.py::StatClient.run
// Latency:    the master's answer, one poll a cycle
// Loops:      st_status_wait: II=1 (one non-blocking read a trip)
// Interfaces: response [stream]: rsp;
//             status [level]: return
// Parameters: none
template <typename RSP>
static uint8_t st_status(RSP &rsp) {
  g_sbw_t w = 0;
  bool got = false;
st_status_wait:
  while (!got) got = GL_NB_READ(rsp, w);
  return (uint8_t)w(7, 0);
}

// Stage:      st_sb
// Function:   dk_seq's status block through the small-buffer master sb_rw, as its client 2
//             (kernel contract 3.9, 3.10; the 32-master map: no master of its own). From
//             dk_seq's stat words (value [63:0], word [79:64], [80] the call's last):
//             - a progress word (word 3, at every barrier) becomes one write request of one
//               beat at the block's base: {magic, 0, 0, progress} (a memory task writes
//               whole beats; status and steps_done are 0 until the call's end);
//             - the call's final words (word 0 to NW - 1, in order) become one write request
//               of ceil(NW / 4) beats at the base, four words a beat. The beats are held
//               until the last word is in and only then is the header sent (contract
//               3.10's rule for a write client, dk-mem 7b7963d: a master that has
//               taken a write's header serves nobody else until its last beat, so the
//               header may leave only when the frame is whole);
//             - a final write the master refuses (a nonzero status word) when the call had
//               no refusal is recorded by one more write of beat 0 with status word 1 =
//               {code, unit sb_rw, phase END} (3.10: "dk_seq records a refused status
//               write itself"; refused again if the region itself is wrong);
//             - then the end-of-call request, and the task ends.
//             One request outstanding (3.10's order rule): each write's status word is
//             taken (st_status) before the next stat word is read.
// Golden:     model/dk_seq.py::StatClient.run
// Latency:    a stat word a trip, plus the master's round trip a request
// Loops:      st_sb_loop: II=none (a plain state machine, GL_NOPIPE: a pipelined loop
//             would hold a word it has read until the next one arrives);
//             st_sb_put: II=none (writes only, counted)
// Interfaces: in [stream]: in;
//             request [stream]: req;
//             response [stream]: rsp;
//             block base, magic, master's unit id [static]: base, magic, unit
// Parameters: NW (stat words of the configuration)
template <int NW, typename IN, typename REQ, typename RSP>
static void st_sb(IN &in, REQ &req, RSP &rsp, uint32_t base, uint64_t magic, uint8_t unit) {
  const int NB = (NW + 3) / 4;
  HLS_UINT(256) buf[NB];  // the final beats, held until the frame is whole (3.10's rule)
  HLS_UINT(256) beat = 0, beat0 = 0;
  bool fin = false, last = false;
  uint16_t nb = 0;
st_sb_loop:
  while (!last) {
    GL_NOPIPE()
    const g_word_t w = in.read();
    const uint16_t idx = (uint16_t)w(79, 64);
    last = w[80] == 1;
    if (!fin && idx != 0) {  // before the final words: a progress word, or nothing to write
      if (idx == 3) {
        g_sbw_t o = 0;
        o(63, 0) = magic;
        o(255, 192) = w(63, 0);
        o[256] = 1;
        req.write(st_req_word(base, 1, true, false));
        req.write(o);
        (void)st_status(rsp);
      }
    } else {  // the final words, word 0 first: gathered, nothing sent yet
      fin = true;
      const uint8_t k = (uint8_t)(idx & 3);
      if (k == 0) beat(63, 0) = w(63, 0);
      if (k == 1) beat(127, 64) = w(63, 0);
      if (k == 2) beat(191, 128) = w(63, 0);
      if (k == 3) beat(255, 192) = w(63, 0);
      if (k == 3 || last) {
        if (nb < NB) buf[nb] = beat;
        if (idx < 4) beat0 = beat;
        nb++;
        beat = 0;
      }
    }
  }
  if (fin) {  // the whole frame is held: the header, then its beats
    const uint16_t n = nb < NB ? nb : (uint16_t)NB;
    req.write(st_req_word(base, n, true, false));
  st_sb_put:
    for (uint16_t i = 0; i < n; i++) {
      GL_NOPIPE()
      g_sbw_t o = 0;
      o(255, 0) = buf[i];
      o[256] = i == n - 1;
      req.write(o);
    }
  }
  const uint8_t st = fin ? st_status(rsp) : (uint8_t)0;
  if (st != 0 && beat0(127, 64) == 0) {  // the refused write, recorded (3.10)
    g_sbw_t o = 0;
    o(255, 0) = beat0;
    o(71, 64) = st;
    o(79, 72) = unit;
    o(95, 88) = 15;  // phase END
    o[256] = 1;
    req.write(st_req_word(base, 1, true, false));
    req.write(o);
    (void)st_status(rsp);
  }
  req.write(st_req_word(0, 0, false, true));
}

// .. the SLR0|1 crossing (2026-11-28): low-rate parallel streams carried across as
// one. The xa_* tasks sit with the producers above the memory side, the xb_* tasks below it.
// Every loop has the pipeline off (hang class 1: no word is held waiting for the next).

// Stage:      cmd_fan3
// Function:   One command stream to three, every word to each in order; ends after END.
// Golden:     model/dk_seq.py::phase_cmds
// Latency:    three writes a word
// Loops:      f3_loop: II=none (GL_NOPIPE)
// Interfaces: in [stream]: in;
//             out [stream]: a, b, c
// Parameters: none
template <typename IN, typename A, typename B, typename C>
static void cmd_fan3(IN &in, A &a, B &b, C &c) {
  bool end = false;
f3_loop:
  while (!end) {
    GL_NOPIPE()
    const g_word_t w = in.read();
    a.write(w);
    b.write(w);
    c.write(w);
    end = (uint8_t)w(7, 0) == 0xFF;
  }
}

// Stage:      kv_frames_merge
// Function:   d_qkv's N per-head S17 streams to one: per APPEND command (opcode 1; kv_app's
//             commands, one per BUILD on every path, VOID ones included) one frame from each
//             head in head order (d_qkv's write order), each to its word with last (bit LB;
//             LB < 0: a frame is one word, the S18 acks);
//             another opcode moves nothing; ends at END. d_qkv writes one frame a head a
//             BUILD (six words, a one-word stub when VOID or refused) into FIFOs at least 8
//             deep, so it never waits on this task.
// Golden:     model/dk_seq.py::phase_cmds (BUILD and APPEND, one each an ATTN phase)
// Latency:    two cycles a word
// Loops:      mg_cmd, mg_frame: II=none (GL_NOPIPE)
// Interfaces: commands [stream]: cmd;
//             per head [stream]: in;
//             merged [stream]: out
// Parameters: none
template <int N, int LB, typename CMD, typename IN, typename OUT>
static void kv_frames_merge(CMD &cmd, IN &in, OUT &out) {
mg_cmd:
  for (;;) {
    GL_NOPIPE()
    const g_word_t c = cmd.read();
    const uint8_t op = (uint8_t)c(7, 0);
    if (op == 0xFF) break;
    if (op != 1) continue;
    for (int j = 0; j < N; j++) {
      HLS_UNROLL();  // constant indices into the stream array
      bool last = false;
    mg_frame:
      while (!last) {
        GL_NOPIPE()
        const auto w = in[j].read();
        out.write(w);
        last = LB < 0 || w[LB < 0 ? 0 : LB] == 1;
      }
    }
  }
}

// Stage:      kv_frames_split
// Function:   The inverse of kv_frames_merge: per APPEND one frame to each head in head
//             order, word by word to its last (bit LB); GL_DEFECT 1 swaps heads 0 and 1 (a
//             planted fault: the toy's check must fail). The per-head FIFOs below are at least
//             8 deep, so a head whose kv_app has not yet taken its APPEND holds its frame
//             without stopping the others.
// Golden:     model/dk_seq.py::phase_cmds
// Latency:    two cycles a word
// Loops:      sp_cmd, sp_frame: II=none (GL_NOPIPE)
// Interfaces: commands [stream]: cmd;
//             merged [stream]: in;
//             per head [stream]: out
// Parameters: GL_DEFECT
template <int N, int LB, typename CMD, typename IN, typename OUT>
static void kv_frames_split(CMD &cmd, IN &in, OUT &out) {
sp_cmd:
  for (;;) {
    GL_NOPIPE()
    const g_word_t c = cmd.read();
    const uint8_t op = (uint8_t)c(7, 0);
    if (op == 0xFF) break;
    if (op != 1) continue;
    for (int j = 0; j < N; j++) {
      HLS_UNROLL();  // constant indices into the stream array
      const int h = (GL_DEFECT == 1 && j < 2) ? 1 - j : j;
      bool last = false;
    sp_frame:
      while (!last) {
        GL_NOPIPE()
        const auto w = in.read();
        out[h].write(w);
        last = LB < 0 || w[LB < 0 ? 0 : LB] == 1;
      }
    }
  }
}

typedef HLS_UINT(136) g_bus_t;  // dk_seq's buses: [127:0] the word, [135:128] its port

// Stage:      cmd_demux
// Function:   dk_seq's command bus to the N command streams of the units: each word to the
//             port its tag names, in order (blocking: a unit's full command FIFO holds the
//             bus, which dk_seq never waits on); ends after N END words (one a port).
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    one word a cycle
// Loops:      dmx_loop: II=none (a plain state machine: GL_NOPIPE)
// Interfaces: bus [stream]: in;
//             ports [stream]: out
// Parameters: none
template <int N, typename IN, typename OUT>
static void cmd_demux(IN &in, OUT &out) {
  int ends = 0;
dmx_loop:
  while (ends < N) {
    GL_NOPIPE()
    const g_bus_t b = in.read();
    const g_word_t w = b(127, 0);
    const int p = (int)(uint8_t)b(135, 128);
    for (int i = 0; i < N; i++) {
      HLS_UNROLL();
      if (i == p) out[i].write(w);
    }
    if ((uint8_t)w(7, 0) == 0xFF) ends++;
  }
}

// Stage:      done_merge
// Function:   The N done streams of the units to dk_seq's done bus: each token tagged with
//             its port, the ports scanned in turn (a token is taken from the first port of
//             the scan that has one); ends when every port has sent its END tokens
//             (end_tok[p], phase 15). A port whose unit has DRAIN (drain[p]: d_qkv,
//             d_anorm) answers DRAIN with a phase-15 token too; DRAIN is only ever its first
//             command of a call (status 1, 3.9 point 6), so a phase-15 token that is such a
//             port's first token of the call is not its END token. Two stages a token, as
//             done_scan (N is at least 2): a trip polls port p, while it is open, into a
//             register with whether it is that port's first token; the next trip writes the
//             registered token and counts it. A port is polled again N trips later, after
//             its token was counted.
// Golden:     model/dk_seq.py::RefSeq.run
// Latency:    two trips a token, one token a trip
// Loops:      mrg_scan: II=1 (one poll and one write a trip)
// Interfaces: ports [stream]: in;
//             bus [stream]: out;
//             END tokens a port [static]: end_tok
// Parameters: none
template <int N, typename IN, typename OUT>
static void done_merge(IN &in, OUT &out, const uint8_t end_tok[N], const uint8_t drain[N]) {
  uint8_t ended[N], want[N];
  bool first[N], dr[N], open[N];
  g_word_t d[N];
  GL_REGS(ended)
  GL_REGS(want)
  GL_REGS(first)
  GL_REGS(dr)
  GL_REGS(open)
  GL_REGS(d)
  int left = 0;
mrg_init:
  for (int k = 0; k < N; k++) {
    HLS_UNROLL();
    ended[k] = 0;
    first[k] = true;
    want[k] = end_tok[k];
    dr[k] = drain[k] != 0;
    open[k] = end_tok[k] != 0;
    left += end_tok[k];
  }
  uint8_t p = 0, q = 0;  // the port polled this trip, the registered token's
  bool v = false, vf = false;  // the register: port q's token t; vf: its port's first token
  g_word_t t = 0;
mrg_scan:
  while (left > 0 || v) {
    GL_PIPELINE()
    const bool was = v, was_first = vf;
    const uint8_t wq = q;
    const g_word_t wt = t;
    bool g[N];
    for (int k = 0; k < N; k++) {  // the poll: port p
      HLS_UNROLL();
      g[k] = false;
      d[k] = 0;
      if (k == p && open[k]) g[k] = GL_NB_READ(in[k], d[k]);
    }
    v = g[p];
    vf = first[p];
    t = d[p];
    q = p;
    p = p + 1 == N ? (uint8_t)0 : (uint8_t)(p + 1);
    if (was) {  // the registered token: written to the bus with its port, counted
      g_bus_t b = 0;
      b(127, 0) = wt;
      b(135, 128) = wq;
      out.write(b);
      first[wq] = false;
      if ((uint8_t)wt(87, 80) == 15 && !(was_first && dr[wq])) {
        if (ended[wq] + 1 == want[wq]) open[wq] = false;
        ended[wq]++;
        left--;
      }
    }
  }
}
#endif
