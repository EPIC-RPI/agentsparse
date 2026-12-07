// The TAPA flow test's graph: an HLS producer, two custom-RTL tasks and an HLS consumer.
// fifo_task: the library cell asp_fifo, exported detached (asp export rtl --wrap tapa
// --detached); inc_task: a small stream unit with no start/done, called for cfg_frames
// output frames (--call frames). Both are our RTL in synthesis and co-simulation, and
// their Verilated RTL in software simulation.
#include <cstdint>

#include <ap_int.h>
#include <tapa.h>

#include "fifo_task_task.h"  // generated: the tasks' definitions (custom-RTL form)
#include "inc_task_task.h"

using word_t = ap_uint<32>;
using frame_t = ap_uint<33>;  // inc_task's FIFO words: data[31:0] | last[32]

void Producer(tapa::mmap<const uint32_t> src, uint32_t n, uint32_t per,
              tapa::ostream<word_t>& push) {
  for (uint32_t i = 0; i < n; ++i) {
#pragma HLS pipeline II = 1
    push.write(word_t(src[i]));
  }
}

void Framer(tapa::istream<word_t>& pop, uint32_t n, uint32_t per,
            tapa::ostream<frame_t>& in) {
  for (uint32_t i = 0; i < n; ++i) {
#pragma HLS pipeline II = 1
    frame_t w = 0;
    w.range(31, 0) = pop.read();
    w[32] = (i % per) == per - 1;
    in.write(w);
  }
}

void Consumer(tapa::istream<frame_t>& out, tapa::mmap<uint32_t> dst, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
#pragma HLS pipeline II = 1
    frame_t w = out.read();
    dst[i] = uint32_t(w.range(31, 0)) ^ (uint32_t(w[32]) << 31);
  }
}

void FlowTop(tapa::mmap<const uint32_t> src, tapa::mmap<uint32_t> dst, uint32_t n,
             uint32_t per, uint32_t per_f, uint32_t frames) {
  tapa::stream<word_t, 8> push("push");
  tapa::stream<word_t, 8> pop("pop");
  tapa::stream<frame_t, 8> in("in");
  tapa::stream<frame_t, 8> out("out");
  tapa::task()
      .invoke(Producer, src, n, per, push)
      .invoke<tapa::detach>(fifo_task, push, pop)
      .invoke(Framer, pop, n, per_f, in)
      .invoke(inc_task, in, out, frames)
      .invoke(Consumer, out, dst, n);
}
