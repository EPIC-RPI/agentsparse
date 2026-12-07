// Properties: sparsify_unit (asp prove sparsify_unit; live assertions in every simulation)
// prove:
// prove:      COUNT_W=8
//
// The unit's ports keep the valid/ready contract, and kept_count is the number of kept
// output transfers since reset, modulo 2^COUNT_W. The element-level behaviour is
// keep_filter's and is proven there.

module sparsify_unit_props #(
    parameter int unsigned DW = 1,  // element bits
    parameter int unsigned CW = 1   // count bits
) (
    input logic                 clk,
    input logic                 rst_n,
    input logic                 in_valid,
    input logic                 in_ready,
    input logic signed [DW-1:0] in_data,
    input logic                 out_valid,
    input logic                 out_ready,
    input logic signed [DW-1:0] out_data,
    input logic                 out_keep,
    input logic        [CW-1:0] kept_count
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;
  /* verilator lint_on PROCASSINIT */
  logic [CW-1:0] shadow_q;  // kept output transfers since reset

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) shadow_q <= '0;
    else if (out_valid && out_ready && out_keep) shadow_q <= shadow_q + 1'b1;
  end
  always_comb begin
    if (seen_q && rst_n) a_kept_count : assert (kept_count == shadow_q);
    if (seen_q && rst_n) c_kept : cover (out_valid && out_ready && out_keep);
  end

  asp_stream_in_chk #(.W(DW), .WAIT(3)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_data)
  );
  asp_stream_out_chk #(.W(DW + 1), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data({out_data, out_keep})
  );

endmodule

bind sparsify_unit sparsify_unit_props #(.DW($bits(in_data)), .CW($bits(kept_count))) u_props (.*);
