// A task with TAPA's port names written for tests/test_stall_sim.py: for each command on
// cmd, one request on req (the command), one answer read from rsp, one done (command xor
// answer). FIXED = 0 reads the answer before it writes the request (what a scheduler may do
// with "write the request, then read the answer" in straight-line code); FIXED = 1 writes
// the request first. Both pass when the answers are offered from the start; only the
// fixed one passes when an answer is offered after its request (--gate rsp:req:0).
`timescale 1ns / 1ps
`default_nettype none
module cn_tapa_ask #(parameter FIXED = 0) (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire [32:0] cmd_s_dout,
  input  wire        cmd_s_empty_n,
  output wire        cmd_s_read,
  input  wire [32:0] cmd_peek_dout,
  input  wire        cmd_peek_empty_n,
  output wire        cmd_peek_read,
  output wire [32:0] req_s_din,
  input  wire        req_s_full_n,
  output wire        req_s_write,
  input  wire [32:0] req_peek,
  input  wire [32:0] rsp_s_dout,
  input  wire        rsp_s_empty_n,
  output wire        rsp_s_read,
  input  wire [32:0] rsp_peek_dout,
  input  wire        rsp_peek_empty_n,
  output wire        rsp_peek_read,
  output wire [32:0] done_s_din,
  input  wire        done_s_full_n,
  output wire        done_s_write,
  input  wire [32:0] done_peek
);
  localparam IDLE = 2'd0, FIRST = 2'd1, SECOND = 2'd2, DONE = 2'd3;
  reg [1:0]  st;
  reg [31:0] c, a;
  // FIRST: the fixed task writes req, the other reads rsp; SECOND: the other one
  wire do_req = (st == FIRST && FIXED != 0) || (st == SECOND && FIXED == 0);
  wire do_rsp = (st == FIRST && FIXED == 0) || (st == SECOND && FIXED != 0);
  assign cmd_s_read = st == IDLE && cmd_s_empty_n;
  assign cmd_peek_read = 1'b0;
  assign req_s_write = do_req && req_s_full_n;
  assign req_s_din = {1'b0, c};
  assign rsp_s_read = do_rsp && rsp_s_empty_n;
  assign rsp_peek_read = 1'b0;
  assign done_s_write = st == DONE && done_s_full_n;
  assign done_s_din = {1'b0, c ^ a};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) st <= IDLE;
    else case (st)
      IDLE: if (cmd_s_empty_n) begin c <= cmd_s_dout[31:0]; st <= FIRST; end
      FIRST: if (req_s_write || rsp_s_read) begin
               if (rsp_s_read) a <= rsp_s_dout[31:0];
               st <= SECOND;
             end
      SECOND: if (req_s_write || rsp_s_read) begin
                if (rsp_s_read) a <= rsp_s_dout[31:0];
                st <= DONE;
              end
      DONE: if (done_s_full_n) st <= IDLE;
    endcase
  end
endmodule
`default_nettype wire
