// The joined test: w_rd streams one weight stripe of the kernel's toy-D image from a real
// async_mmap into the lane group of lin4 (its RTL `l4_unit`, as a TAPA custom-RTL
// task: the TAPA probe's export `l4_call` = l4_unit + start/done after cfg_frames output
// frames, a project note), whose row words a sink stores. `Frame` is the stream harness's
// framing that lin4's l4_unit takes (one activation frame, then the weight frame, on one
// input); in the kernel, lin4's top takes xq and wb_k on two inputs, so Frame is test
// scaffolding, not a kernel task.
#include "dk_scaffold.h"

typedef ap_uint<129> row_t;  // l4_unit's out: row word [127:0], last [128]

#ifndef TAPA_TARGET_DEVICE_
// software simulation: the Verilated RTL of the task (tapa/l4_model.cpp, the probe's)
void l4_task_model(tapa::istream<wbeat_t> &in, tapa::ostream<row_t> &out, uint64_t cfg_user,
                   uint32_t cfg_frames);
#endif

// The RTL task as a placeholder HLS task (a project note, T3/W4): tapa pack --custom-rtl puts
// the exported wrapper in its place after its generated .v files are removed.
void l4_task(tapa::istream<wbeat_t> &in, tapa::ostream<row_t> &out, ap_uint<48> cfg_user,
             ap_uint<32> cfg_frames) {
#ifndef TAPA_TARGET_DEVICE_
  l4_task_model(in, out, uint64_t(cfg_user), uint32_t(cfg_frames));
#else
  for (uint32_t i = 0; i < uint32_t(cfg_frames); ++i) {
    row_t w = in.read().range(128, 0);
    w[0] = w[0] ^ cfg_user[0];
    out.write(w);
  }
#endif
}

// l4_unit's input frame, n times: the activation frame (read to its last, which is
// cleared: l4_demux cuts the frame by the header's count) and then the weight frame,
// whose last ends the input frame
void Frame(tapa::istream<wbeat_t> &x, tapa::istream<wbeat_t> &wb, tapa::ostream<wbeat_t> &in,
           uint32_t n) {
  for (uint32_t f = 0; f < n; f++) {
    for (bool more = true; more;) {
#pragma HLS pipeline II = 1
      wbeat_t w = x.read();
      more = !w[256];
      w[256] = 0;
      in.write(w);
    }
    for (bool more = true; more;) {
#pragma HLS pipeline II = 1
      const wbeat_t w = wb.read();
      in.write(w);
      more = !w[256];
    }
  }
}

DK_SNK(SnkRow, row_t)

void JoinTop(tapa::mmap<bus_t> cmd_in, uint32_t n_cmd, tapa::mmap<bus_t> x_in, uint32_t n_x,
             tapa::mmap<beat_t> mem, tapa::mmap<bus_t> row_out, uint32_t n_rows,
             uint64_t cfg_user, uint32_t cfg_frames, uint32_t n_frames) {
  tapa::stream<cmd_t, 4> cmd("cmd");
  tapa::stream<wbeat_t, 32> x("x");
  tapa::stream<wbeat_t, 32> wb("wb");
  tapa::stream<wbeat_t, 32> in("in");
  tapa::stream<row_t, 32> rows("rows");
  tapa::task()
      .invoke(SrcCmd, cmd_in, n_cmd, cmd)
      .invoke(SrcTok, x_in, n_x, x)
      .invoke(w_rd, cmd, mem, wb)
      .invoke(Frame, x, wb, in, n_frames)
      .invoke(l4_task, in, rows, cfg_user, cfg_frames)
      .invoke(SnkRow, rows, row_out, n_rows);
}
