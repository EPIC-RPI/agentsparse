// Properties: asp_adder_tree (asp prove --library asp_adder_tree; live assertions in every
//             simulation that instantiates it). Ported from an earlier bounded check
//             (fv_asp_adder_tree.sv, 24 cycles) to a proof.
// prove:      N=5 W=2 R=2
// prove:      N=3 W=3 R=1
// prove:      N=1 W=4 R=1
//
// Both streams keep the valid/ready contract; an input is accepted within three cycles
// when the output side withholds ready at most two; and the sums leave in order, one per
// accepted input, each the exact signed sum of its N inputs (computed here from the
// contract, not from the tree), with at most STAGES in flight.

module asp_adder_tree_props #(
    parameter int unsigned N  = 1,  // inputs
    parameter int unsigned W  = 1,  // input bits (signed)
    parameter int unsigned SW = 1,  // sum bits
    parameter int unsigned ST = 1   // pipeline stages
) (
    input logic           clk,
    input logic           rst_n,
    input logic           in_valid,
    input logic           in_ready,
    input logic [N*W-1:0] in_data,
    input logic           out_valid,
    input logic           out_ready,
    input logic [ SW-1:0] out_sum
);

  logic signed [SW-1:0] want;  // the exact sum of this input's N values

  always_comb begin
    want = '0;
    for (int unsigned i = 0; i < N; i++) want = want + SW'($signed(in_data[i*W+:W]));
  end

  asp_stream_in_chk #(.W(N * W), .WAIT(3)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_data)
  );
  asp_stream_out_chk #(.W(SW), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_sum)
  );
  asp_stream_order_chk #(.W(SW), .HOLD(ST)) u_order_chk (
      .clk, .rst_n, .in_valid, .in_ready, .in_data(want), .out_valid, .out_ready,
      .out_data(out_sum)
  );

endmodule

bind asp_adder_tree asp_adder_tree_props #(.N(N), .W(W), .SW(SW), .ST(STAGES)) u_props (.*);
