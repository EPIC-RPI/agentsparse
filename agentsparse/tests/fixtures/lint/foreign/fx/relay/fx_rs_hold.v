// Written for the agentsparse tests: a stage whose valid has an enable. A register that
// holds its value when the enable is low is state (its own value feeds it): S14 still.
module fx_rs_hold (
    input  wire       clk,
    input  wire       ce,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output reg        out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
  assign in_ready = out_ready;
  always @(posedge clk) begin
    if (ce) begin
      out_valid <= in_valid;
      out_data  <= in_data;
    end
  end
endmodule
