// A task with TAPA's port names written for tests/test_stall_sim.py: for each command word
// on cmd, one done word (the command's value plus one). FIXED = 0 behaves as a stall-style
// pipeline over commands: the done word of command i is written only when command i+1 has
// arrived (the last command, bit 31 set, drains at once). FIXED = 1 writes it at once. Both
// pass when every command is offered from the start; only the fixed one passes when the
// next command waits for the previous done (asp harness stall --gate cmd:done).
`timescale 1ns / 1ps
`default_nettype none
module cn_tapa_hold #(parameter FIXED = 0) (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire [32:0] cmd_s_dout,
  input  wire        cmd_s_empty_n,
  output wire        cmd_s_read,
  input  wire [32:0] cmd_peek_dout,
  input  wire        cmd_peek_empty_n,
  output wire        cmd_peek_read,
  output wire [32:0] done_s_din,
  input  wire        done_s_full_n,
  output wire        done_s_write,
  input  wire [32:0] done_peek
);
  reg        held;       // a command read, its done not written yet
  reg [31:0] word;
  // read a new command when nothing is held, or (held) when its done goes out with it
  wire release_ = held && done_s_full_n && (FIXED != 0 || cmd_s_empty_n || word[31]);
  wire take = cmd_s_empty_n && (!held || (release_ && !word[31] && FIXED == 0));
  assign cmd_s_read = take;
  assign cmd_peek_read = 1'b0;
  assign done_s_write = release_;
  assign done_s_din = {1'b0, word + 32'd1};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) held <= 1'b0;
    else if (take) begin held <= 1'b1; word <= cmd_s_dout[31:0]; end
    else if (release_) held <= 1'b0;
  end
endmodule
`default_nettype wire
