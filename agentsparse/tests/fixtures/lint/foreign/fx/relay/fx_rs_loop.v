// Written for the agentsparse tests: a valid that keeps itself until it is taken (a
// loop through its own value), no reset: S14 still.
module fx_rs_loop (
    input  wire       clk,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output reg        out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
  assign in_ready = !out_valid || out_ready;
  always @(posedge clk) begin
    out_valid <= out_valid ? !out_ready | in_valid : in_valid;
    out_data  <= in_ready ? in_data : out_data;
  end
endmodule
