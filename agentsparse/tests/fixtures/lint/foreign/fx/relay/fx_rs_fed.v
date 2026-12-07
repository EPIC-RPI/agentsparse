// Written for the agentsparse tests: a plain register (no enable, no loop of its own) fed
// by a counter that has no reset: it never becomes defined, so S14 still reports it.
module fx_rs_fed (
    input  wire       clk,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output reg        out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
  reg [3:0] cnt;
  assign in_ready = out_ready;
  always @(posedge clk) begin
    cnt       <= cnt + 4'd1;
    out_valid <= in_valid & cnt[3];
    out_data  <= in_data;
  end
endmodule
