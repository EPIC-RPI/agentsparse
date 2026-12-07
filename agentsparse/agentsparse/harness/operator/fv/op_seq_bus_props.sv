// Properties: op_seq_bus (asp prove --harness operator op_seq_bus)
// prove:      depth=24
//
// The sequencer's AXI-Lite master keeps the valid/ready contract on every channel it
// drives (AW, W, AR: valid held and the payload stable until taken), takes a client's
// request only while idle (the writer first), has at most one transaction in flight
// (an AW and its W, or an AR, never both), and answers a client exactly once per request,
// after the slave's response, to the client that asked (a new request may be taken in
// the cycle the previous answer is given). The clients' and the slave's side of the
// contract are assumed (asp_stream_in_chk).

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_bus_chk (
    input logic clk,
    input logic rst_n,
    input logic ex_valid,
    input logic ex_ready,
    input logic wt_valid,
    input logic wt_ready,
    input logic m_awvalid,
    input logic m_awready,
    input logic m_wvalid,
    input logic m_wready,
    input logic m_bvalid,
    input logic m_bready,
    input logic m_arvalid,
    input logic m_arready,
    input logic m_rvalid,
    input logic m_rready,
    input logic rsp_valid,
    input logic rsp_owner
);
  logic seen_q = 1'b0;  // a reset has passed
  logic [1:0] open_q = '0;  // requests taken, not yet answered (0 or 1)
  logic [1:0] aw_q = '0, w_q = '0, ar_q = '0;  // channel handshakes, not yet answered
  logic owner_q = 1'b0;  // the client of the request in flight
  logic live, take_ex, take_wt;
  assign live = rst_n && seen_q;
  assign take_ex = ex_valid && ex_ready;
  assign take_wt = wt_valid && wt_ready;
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      open_q <= '0;
      aw_q <= '0;
      w_q <= '0;
      ar_q <= '0;
    end else begin
      open_q <= open_q + 2'(take_ex || take_wt) - 2'(rsp_valid);
      aw_q <= aw_q + 2'(m_awvalid && m_awready) - 2'(m_bvalid && m_bready);
      w_q <= w_q + 2'(m_wvalid && m_wready) - 2'(m_bvalid && m_bready);
      ar_q <= ar_q + 2'(m_arvalid && m_arready) - 2'(m_rvalid && m_rready);
      if (take_ex || take_wt) owner_q <= take_wt;
    end
  end
  always @(posedge clk) begin
    if (live) begin
      a_one_request : assert (open_q <= 2'd1);
      a_one_channel : assert (aw_q <= 2'd1 && w_q <= 2'd1 && ar_q <= 2'd1
                              && !(ar_q != '0 && (aw_q != '0 || w_q != '0)));
      a_idle_only : assert (!(take_ex || take_wt) || open_q == '0 || rsp_valid);
      a_writer_first : assert (!(ex_valid && wt_ready));
      a_answer_after : assert (!rsp_valid || open_q == 2'd1);
      a_answer_owner : assert (!rsp_valid || rsp_owner == owner_q);
      a_no_issue_idle : assert (open_q != '0 || !(m_awvalid || m_wvalid || m_arvalid));
      c_write : cover (m_bvalid && m_bready);
      c_read : cover (m_rvalid && m_rready);
      c_both : cover (ex_valid && wt_valid);
    end
  end
endmodule

bind op_seq_bus asp_stream_in_chk #(.W(1 + `MP_AXIL_ADDR_W + `MP_AXIL_DATA_W)) u_ex_chk (.clk, .rst_n, .valid(ex_valid), .ready(ex_ready), .data({ex_write, ex_addr, ex_wdata}));
bind op_seq_bus asp_stream_in_chk #(.W(1 + `MP_AXIL_ADDR_W + `MP_AXIL_DATA_W)) u_wt_chk (.clk, .rst_n, .valid(wt_valid), .ready(wt_ready), .data({wt_write, wt_addr, wt_wdata}));
bind op_seq_bus asp_stream_out_chk #(.W(`MP_AXIL_ADDR_W)) u_aw_chk (.clk, .rst_n, .valid(m_awvalid), .ready(m_awready), .data(m_awaddr));
bind op_seq_bus asp_stream_out_chk #(.W(`MP_AXIL_DATA_W + `MP_AXIL_STRB_W)) u_w_chk (.clk, .rst_n, .valid(m_wvalid), .ready(m_wready), .data({m_wdata, m_wstrb}));
bind op_seq_bus asp_stream_out_chk #(.W(`MP_AXIL_ADDR_W)) u_ar_chk (.clk, .rst_n, .valid(m_arvalid), .ready(m_arready), .data(m_araddr));
bind op_seq_bus asp_stream_in_chk #(.W(`MP_AXI_RESP_W)) u_b_chk (.clk, .rst_n, .valid(m_bvalid), .ready(m_bready), .data(m_bresp));
bind op_seq_bus asp_stream_in_chk #(.W(`MP_AXIL_DATA_W + `MP_AXI_RESP_W)) u_r_chk (.clk, .rst_n, .valid(m_rvalid), .ready(m_rready), .data({m_rdata, m_rresp}));
bind op_seq_bus op_seq_bus_chk u_chk (.*);
