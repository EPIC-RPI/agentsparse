// Written for the agentsparse tests in the style a generator emits (Verilog-2005, `reg`,
// `always @`, literals, no header): a one-entry register slice whose valid and payload
// are registered and reset. Clean under the foreign profile; house style reports it.
`timescale 1ns / 1ps
module gen_reg_slice (
    input  wire        ap_clk,
    input  wire        ap_rst_n,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [31:0] in_data,
    output reg         out_valid,
    input  wire        out_ready,
    output reg  [31:0] out_data
);
  assign in_ready = !out_valid || out_ready;
  always @(posedge ap_clk) begin
    if (ap_rst_n == 1'b0) begin
      out_valid <= 1'b0;
      out_data  <= 32'h00000000;
    end else if (in_ready) begin
      out_valid <= in_valid;
      out_data  <= in_data + 32'd7;
    end
  end
endmodule
