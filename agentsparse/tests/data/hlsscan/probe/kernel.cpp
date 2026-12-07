// One task of each co-simulation-only hang class in a small TAPA graph, written for
// tests/test_hls_hangs.py (2026-11-28). Built with -DFIXED=0 each task hangs when its next
// input waits for its output; with -DFIXED=1 each carries the fix docs/verification.md
// gives ("Two HLS hangs only co-simulation shows"). A command's bit 31 marks the last.
#include <cstdint>
#include <tapa.h>

#ifndef FIXED
#define FIXED 0
#endif

// class 1: the loop over commands, pipelined in stall style, writes the done word of a
// command at a later iteration than its read: it holds it until the next command comes
void Hold(tapa::istream<uint32_t>& hold_cmd, tapa::ostream<uint32_t>& hold_done) {
hold_loop:
  for (;;) {
#if FIXED
#pragma HLS pipeline off
#else
#pragma HLS pipeline II = 1 style = stp
#endif
    const uint32_t c = hold_cmd.read();
    hold_done.write(c * 2654435761u + 1u);
    if (c >> 31) break;
  }
}

// class 2: send the request, then read its answer, in straight-line code; the scheduler
// may read first. The fix: the read in a loop entered after the write has gone out.
void Ask(tapa::istream<uint32_t>& ask_cmd, tapa::ostream<uint32_t>& ask_req,
         tapa::istream<uint32_t>& ask_rsp, tapa::ostream<uint32_t>& ask_done) {
ask_loop:
  for (;;) {
#pragma HLS pipeline off
    const uint32_t c = ask_cmd.read();
#if FIXED
    bool sent = false;
  ask_send:
    while (!sent) {
#pragma HLS pipeline off
      sent = ask_req.try_write(c);
    }
    uint32_t a = 0;
    bool got = false;
  ask_poll:
    while (!got) {
#pragma HLS pipeline off
      got = ask_rsp.try_read(a);
    }
#else
    ask_req.write(c);
    const uint32_t a = ask_rsp.read();
#endif
    ask_done.write(c ^ a);
    if (c >> 31) break;
  }
}

void Load(tapa::mmap<const uint32_t> mem, uint32_t n, tapa::ostream<uint32_t>& to) {
  for (uint32_t i = 0; i < n; ++i) to.write(mem[i]);
}
void Store(tapa::istream<uint32_t>& from, tapa::mmap<uint32_t> mem, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) mem[i] = from.read();
}
void Answer(tapa::istream<uint32_t>& question, tapa::ostream<uint32_t>& answer, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) answer.write(question.read() + 7u);
}

void HangTop(tapa::mmap<const uint32_t> hold_src, tapa::mmap<uint32_t> hold_dst,
             tapa::mmap<const uint32_t> ask_src, tapa::mmap<uint32_t> ask_dst, uint32_t n) {
  // one stream a declaration: TAPA gives a depth to the first declarator only, and the top
  // then fails ("externally connected fifos should have one direction")
  tapa::stream<uint32_t, 4> s_hold_cmd("s_hold_cmd");
  tapa::stream<uint32_t, 4> s_hold_done("s_hold_done");
  tapa::stream<uint32_t, 4> s_ask_cmd("s_ask_cmd");
  tapa::stream<uint32_t, 4> s_ask_req("s_ask_req");
  tapa::stream<uint32_t, 4> s_ask_rsp("s_ask_rsp");
  tapa::stream<uint32_t, 4> s_ask_done("s_ask_done");
  tapa::task()
      .invoke(Load, hold_src, n, s_hold_cmd)
      .invoke(Hold, s_hold_cmd, s_hold_done)
      .invoke(Store, s_hold_done, hold_dst, n)
      .invoke(Load, ask_src, n, s_ask_cmd)
      .invoke(Ask, s_ask_cmd, s_ask_req, s_ask_rsp, s_ask_done)
      .invoke(Answer, s_ask_req, s_ask_rsp, n)
      .invoke(Store, s_ask_done, ask_dst, n);
}
