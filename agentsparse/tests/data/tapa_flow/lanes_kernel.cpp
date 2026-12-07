// The TAPA flow test's bundle graph: one source and one sink task per lane around
// lanes_task, the study unit tst_lanes (a [stream x N] bundle each way, N = 2) exported
// detached; each lane its own FIFO pair (lanes_task_words.h).
#include <cstdint>

#include <ap_int.h>
#include <tapa.h>

#include "lanes_task_task.h"

using word_t = ap_uint<33>;  // data[31:0] | last[32]

void LaneSrc(tapa::mmap<const uint32_t> src, uint32_t n, uint32_t per,
             tapa::ostream<word_t>& out) {
  for (uint32_t i = 0; i < n; ++i) {
    word_t w = 0;
    w.range(31, 0) = src[i];
    w[32] = (i % per) == per - 1;
    out.write(w);
  }
}

void LaneSink(tapa::istream<word_t>& in, tapa::mmap<uint32_t> dst, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    word_t w = in.read();
    dst[i] = uint32_t(w.range(31, 0)) ^ (uint32_t(w[32]) << 31);
  }
}

void LanesTop(tapa::mmap<const uint32_t> s0, tapa::mmap<const uint32_t> s1,
              tapa::mmap<uint32_t> d0, tapa::mmap<uint32_t> d1, uint32_t n, uint32_t per) {
  tapa::stream<word_t, 8> l_0("l_0"), l_1("l_1"), m_0("m_0"), m_1("m_1");
  tapa::task()
      .invoke(LaneSrc, s0, n, per, l_0)
      .invoke(LaneSrc, s1, n, per, l_1)
      .invoke<tapa::detach>(lanes_task, l_0, l_1, m_0, m_1)
      .invoke(LaneSink, m_0, d0, n)
      .invoke(LaneSink, m_1, d1, n);
}
