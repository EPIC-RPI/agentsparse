// Properties: sparsify_hls (asp prove sparsify_hls; live assertions in every simulation)
//
// The unit's ports keep the valid/ready contract at its boundary, whatever the generated
// RTL inside does: an output offered stays offered and unchanged until taken, and an
// input offered is taken within WAIT cycles while the output is drained fairly. The
// element-level behaviour is checked against the golden model by the testbench (the C
// core's stages are not modules of their own in the generated RTL).

module sparsify_hls_props #(
    parameter int unsigned DW = 1  // element bits
) (
    input logic                 clk,
    input logic                 rst_n,
    input logic                 in_valid,
    input logic                 in_ready,
    input logic signed [DW-1:0] in_data,
    input logic                 out_valid,
    input logic                 out_ready,
    input logic signed [DW-1:0] out_data,
    input logic                 out_keep
);

  asp_stream_in_chk #(.W(DW), .WAIT(4)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_data)
  );
  asp_stream_out_chk #(.W(DW + 1), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data({out_data, out_keep})
  );

endmodule

bind sparsify_hls sparsify_hls_props #(.DW($bits(in_data))) u_props (.*);
