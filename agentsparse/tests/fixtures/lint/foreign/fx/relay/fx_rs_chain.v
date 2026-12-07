// Written for the agentsparse tests: two relay stages in a row, reset tied low (S14 in
// the foreign profile: no feedback, defined two cycles after the inputs; a note).
module fx_rs_chain (
    input  wire       clk,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output wire [7:0] out_data
);
  wire       v1, r1;
  wire [7:0] d1;
  fx_rs_stage #(.W(8)) u0 (.clk(clk), .reset(1'b0), .in_valid(in_valid), .in_ready(in_ready),
                           .in_data(in_data), .out_valid(v1), .out_ready(r1), .out_data(d1));
  fx_rs_stage #(.W(8)) u1 (.clk(clk), .reset(1'b0), .in_valid(v1), .in_ready(r1),
                           .in_data(d1), .out_valid(out_valid), .out_ready(out_ready),
                           .out_data(out_data));
endmodule
