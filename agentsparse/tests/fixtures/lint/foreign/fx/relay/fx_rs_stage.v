// Written for the agentsparse tests: one stage of a relay station as a
// dataflow framework emits it. No reset (the framework ties it low); every register is
// rewritten every cycle from the stage's inputs: no enable, no loop. Its valid and ready
// are unknown after power-up only until the first clock edge with defined inputs.
module fx_rs_stage #(parameter W = 8) (
    input  wire         clk,
    input  wire         reset,
    input  wire         in_valid,
    output reg          in_ready,
    input  wire [W-1:0] in_data,
    output reg          out_valid,
    input  wire         out_ready,
    output reg  [W-1:0] out_data
);
  always @(posedge clk) begin
    out_data  <= in_data;
    out_valid <= in_valid;
    in_ready  <= out_ready;
  end
endmodule
