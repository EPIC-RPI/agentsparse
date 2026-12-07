// Properties: op_seq_regs (asp prove --harness operator op_seq_regs)
// prove:      depth=16
//
// The first link of the host gate's start race (op_seq_hostgate_props.sv): a
// START written to CTRL while the sequencer is idle pulses start in the
// cycle its B is first offered, never later; op_seq_step_props.sv proves busy high the
// cycle after that start, so a host write decided after the START's B sees busy high
// (unless the program already halted). A START written while a program runs pulses
// nothing (ERR_START is the host's to see). The host's side is assumed: AXI-Lite as XRT
// drives it, one write in flight (its AW and its W; op_seq_regs takes each in the
// cycle it is offered then, so no hold rule is needed).

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_regs_chk (
    input logic                       clk,
    input logic                       rst_n,
    input logic                       s_awvalid,
    input logic                       s_awready,
    input logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input logic                       s_wvalid,
    input logic                       s_wready,
    input logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input logic                       s_bvalid,
    input logic                       s_bready,
    input logic                       start,
    input logic                       busy
);
  logic seen_q = 1'b0;  // a reset has passed
  logic aw_q = 1'b0;  // the write in flight: its AW was taken
  logic w_q = 1'b0;  // its W was taken
  logic ctrl_q = 1'b0;  // its AW named CTRL (word 0 of the window)
  logic go_q = 1'b0;  // its W set START (bit 0)
  logic b_q = 1'b0;  // its B was offered already
  logic busy_q = 1'b0;  // busy last cycle
  logic live, b_first;
  assign live = rst_n && seen_q;
  assign b_first = s_bvalid && !b_q;
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    busy_q <= busy;
    if (!rst_n) {aw_q, w_q, ctrl_q, go_q, b_q} <= '0;
    else if (s_bvalid && s_bready) {aw_q, w_q, b_q} <= '0;
    else begin
      if (s_awvalid && s_awready) {aw_q, ctrl_q} <= {1'b1, s_awaddr[7:2] == 6'd0};
      if (s_wvalid && s_wready) {w_q, go_q} <= {1'b1, s_wdata[0]};
      if (s_bvalid) b_q <= 1'b1;
    end
  end
  always @(posedge clk) begin
    if (live) begin
      m_one_aw : assume (!(s_awvalid && aw_q));  // one write in flight
      m_one_w : assume (!(s_wvalid && w_q));
      // B is first offered in the cycle after the write took effect (aw_q, w_q held then)
      a_start_with_b : assert (!(b_first && ctrl_q && go_q && !busy_q) || start);
      a_start_only_with_b : assert (!start || (b_first && ctrl_q && go_q && !busy_q));
      c_start : cover (start);
      c_start_busy : cover (b_first && ctrl_q && go_q && busy_q);
    end
  end
endmodule

bind op_seq_regs op_seq_regs_chk u_chk (.clk, .rst_n, .s_awvalid, .s_awready, .s_awaddr, .s_wvalid, .s_wready, .s_wdata, .s_bvalid, .s_bready, .start, .busy);
