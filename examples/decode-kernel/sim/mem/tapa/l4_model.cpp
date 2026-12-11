// Software-simulation body of l4_task: the exported wrapper l4_task (asp export cmodel of
// the TAPA probe's l4_call, a project note, Verilator) stepped one clock at a time against the
// TAPA streams. Copied unchanged otherwise from the probe (w3/tapaP/g3b/model.cpp).
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <vector>

#include <ap_int.h>
#include <tapa.h>

#include "asp_ports.h"

using in_t = ap_uint<257>;
using out_t = ap_uint<129>;

template <int W>
static void to_bytes(const ap_uint<W>& v, uint8_t* b, int n) {
  for (int i = 0; i < n; ++i) b[i] = (8 * i < W) ? uint8_t(v.range(std::min(8 * i + 7, W - 1), 8 * i)) : 0;
}

void l4_task_model(tapa::istream<in_t>& in, tapa::ostream<out_t>& out,
                   uint64_t cfg_user, uint32_t cfg_frames) {
  asp::Model<asp_gen::Unit> m;
  m.set("ap_start", 0);
  m.set("in_s_empty_n", 0);
  m.set("out_s_full_n", 1);
  m.reset(16);
  m.set("cfg_user", cfg_user);
  m.set("cfg_frames", cfg_frames);
  bool start = true;
  for (uint64_t cyc = 0;; ++cyc) {
    in_t head;
    const bool have = in.try_peek(head);  // FIFO head, as TAPA's FIFO shows it
    uint8_t b[33];
    to_bytes(head, b, 33);                // bit 257 (EoT) stays 0: never closed here
    m.set_bytes("in_s_dout", b, 33);
    m.set("in_s_empty_n", have);
    const bool full = out.full();
    m.set("out_s_full_n", !full);
    m.set("ap_start", start);
    m.eval();
    const bool rd = m.get("in_s_read"), wr = m.get("out_s_write");
    const bool ready = m.get("ap_ready"), done = m.get("ap_done");
    std::vector<uint8_t> o = m.get_bytes("out_s_din");
    m.step();
    if (rd) in.read();
    if (wr) {
      out_t w = 0;
      for (int i = 16; i >= 0; --i) w = (w << 8) | o[i];
      out.write(w & ((out_t(1) << 129) - 1));
    }
    if (ready) start = false;
    if (done) break;
  }
}
