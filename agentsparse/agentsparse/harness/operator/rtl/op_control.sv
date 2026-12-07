// Module:     op_control
// Function:   The operator shell's control side: reset synchronizer, the registers
//             (op_csr), the call state (run from start to the unit's done; busy until the
//             drain and the checksum are idle too), the completed-call count, the result
//             word and the counters (op_counters).
// Golden:     model/shell.py::control
// Latency:    START write -> unit start 1 cycle; unit done -> run low and calls + 1 next
//             cycle; a START is accepted from the second cycle after the call went idle
// Interfaces: ap_rst_n in, rst_n out (synchronous, released after 2 cycles), rst_ni out
//             (registered: the synchronizer's output, rst_n itself; the units' vendored
//             cells, harness/reset.py);
//             s_* (AXI-Lite slave); start, run, unit_sel, frames, frame_bytes, cfg_user, out_base,
//             out_bytes, opnd_base, opnd_bytes (call control out); done, drain_idle,
//             csum_idle, feed_idle, res_ev / in_ev (counter events), res_arvalid /
//             res_rvalid (resident port in use), checksum (in)
// Parameters: ADDR_W, CFG_W, FRAMES_W, CALLS_W, STATUS_W, N_OPND, OPND_BYTES_W, EV_W,
//             OP_N_COUNTERS, CNT_W, CSUM_W, SEL_W, BEATS_W, OCC_W, BEAT_BYTES,
//             AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W
`include "mp_params.svh"
`include "op_params.svh"

module op_control #(
    parameter int unsigned N_UNITS = 1  // units behind the unit select
) (
    input  logic clk,
    input  logic ap_rst_n,
    output logic rst_n,
    output logic rst_ni,

    input  logic                       s_awvalid,
    output logic                       s_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input  logic                       s_wvalid,
    output logic                       s_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input  logic [`MP_AXIL_STRB_W-1:0] s_wstrb,
    output logic                       s_bvalid,
    input  logic                       s_bready,
    output logic [ `MP_AXI_RESP_W-1:0] s_bresp,
    input  logic                       s_arvalid,
    output logic                       s_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_araddr,
    output logic                       s_rvalid,
    input  logic                       s_rready,
    output logic [`MP_AXIL_DATA_W-1:0] s_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] s_rresp,

    output logic                                   start,
    output logic                                   run,
    output logic [                  `MP_SEL_W-1:0] unit_sel,
    output logic [               `OP_FRAMES_W-1:0] frames,
    output logic [           `OP_OPND_BYTES_W-1:0] frame_bytes,
    output logic [                  `MP_CFG_W-1:0] cfg_user,
    output logic [                 `MP_ADDR_W-1:0] out_base,
    output logic [           `OP_OPND_BYTES_W-1:0] out_bytes,
    output logic [      `OP_N_OPND*`MP_ADDR_W-1:0] opnd_base,
    output logic [`OP_N_OPND*`OP_OPND_BYTES_W-1:0] opnd_bytes,

    input logic                   done,
    input logic                   drain_idle,
    input logic                   csum_idle,
    input logic                   feed_idle,
    // counter events, per port: {req_fire, rsp_fire, req_stall, rsp_stall, s_fire,
    // s_stall} with s = the stream on that side (output for res, input for in)
    input logic [   `OP_EV_W-1:0] res_ev,
    input logic [`MP_BEATS_W-1:0] res_beats,
    input logic [  `MP_OCC_W-1:0] res_occ,
    input logic                   res_arvalid,
    input logic                   res_rvalid,
    input logic [   `OP_EV_W-1:0] in_ev,
    input logic [`MP_BEATS_W-1:0] in_beats,
    input logic [  `MP_OCC_W-1:0] in_occ,
    input logic [ `MP_CSUM_W-1:0] checksum
);

  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // bytes per beat, log2
  localparam int unsigned OUT_IDX = 6;  // out_beats in the first set (model/config.py)
  localparam int unsigned DW = `MP_AXIL_DATA_W;


  logic run_q, run_d, busy, busy_q, busy_d, csr_start;
  logic [`OP_CALLS_W-1:0] calls_q, calls_d;
  logic [`MP_CNT_W*`OP_N_COUNTERS-1:0] counters;
  logic [`MP_CNT_W-1:0] out_beats, res_active;

  // Reset synchronizer: the library's sync (two stages, as the hand-written copy had; its
  // own reset tied off, so its flops hold no reset either, and it carries the
  // synchronizer attributes async_reg / dont_touch). Its output is a flop, so it is also
  // the units' cell reset rst_ni (harness/reset.py): a vendored cell leaves reset on the
  // same edge as the unit's own flops. (A second instance for rst_ni alone was merged
  // back into this one by Vivado: an identical clone.)
  sync #(
      .STAGES    (2),
      .ResetValue(1'b0)
  ) u_rst_sync (
      .clk_i   (clk),
      .rst_ni  (1'b1),
      .serial_i(ap_rst_n),
      .serial_o(rst_n)
  );

  assign rst_ni = rst_n;

  // A START while a call, its drain or its checksum is still in progress is ignored. The
  // test uses busy registered (and set by the start itself), so the drain's and the
  // checksum's idle compares never reach start's fan-out into the units; a START can
  // only come several cycles after the host read STATUS idle, so none is lost.
  assign start   = csr_start && !busy_q;
  assign busy    = run_q || !drain_idle || !csum_idle;
  assign busy_d  = busy || start;
  assign run_d   = start || (run_q && !done);
  assign calls_d = calls_q + `OP_CALLS_W'(run_q && done);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      run_q   <= 1'b0;
      busy_q  <= 1'b0;
      calls_q <= '0;
    end else begin
      run_q   <= run_d;
      busy_q  <= busy_d;
      calls_q <= calls_d;
    end
  end
  assign run       = run_q;
  assign out_beats = counters[`MP_CNT_W*OUT_IDX+:`MP_CNT_W];

  op_csr #(
      .N_UNITS(N_UNITS)
  ) u_csr (
      .clk,
      .rst_n,
      .s_awvalid,
      .s_awready,
      .s_awaddr,
      .s_wvalid,
      .s_wready,
      .s_wdata,
      .s_wstrb,
      .s_bvalid,
      .s_bready,
      .s_bresp,
      .s_arvalid,
      .s_arready,
      .s_araddr,
      .s_rvalid,
      .s_rready,
      .s_rdata,
      .s_rresp,
      .start (csr_start),
      .unit_sel,
      .frames,
      .frame_bytes,
      .cfg_user,
      .out_base,
      .out_bytes,
      .opnd_base,
      .opnd_bytes,
      .status({feed_idle, drain_idle, run_q, busy}),
      .calls (calls_q),
      .result(DW'(out_beats << BB_BITS)),
      .counters,
      .active(res_active),
      .checksum
  );

  op_counters u_counters (
      .clk,
      .rst_n,
      .start,
      .run   (run_q),
      .res_ev,
      .res_beats,
      .res_occ,
      .res_arvalid,
      .res_rvalid,
      .in_ev,
      .in_beats,
      .in_occ,
      .counters,
      .active(res_active)
  );

endmodule : op_control
