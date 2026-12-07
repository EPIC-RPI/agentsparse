// Properties: late_stall (the stream contracts of both sides)
// prove:
module late_stall_props (
    input logic       clk,
    input logic       rst_n,
    input logic       in_valid,
    input logic       in_ready,
    input logic [3:0] in_data,
    input logic       out_valid,
    input logic       out_ready,
    input logic [3:0] out_data
);
  asp_stream_in_chk #(.W(4)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_data)
  );
  asp_stream_out_chk #(.W(4), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_data)
  );
endmodule

bind late_stall late_stall_props u_props (.*);
