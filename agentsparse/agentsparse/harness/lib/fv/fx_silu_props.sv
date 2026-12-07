// Properties: fx_silu, vendored unmodified from fable5_llm (asp prove --library fx_silu;
//             live assertions in every simulation that instantiates it). Ours, Apache-2.0.
// prove:      reset=rstn cover_depth=20
// prove:      ROM_FILE=lib:third_party/fable5_llm/rtl/roms/sigmoid_pair_rom.hex
//
// out_valid is in_valid seven cycles earlier, once the pipeline has seen eight edges
// (its valid registers have no reset: before that out_valid is whatever they started
// with, reset or not; the eighth edge leaves a margin for a simulation edge at time 0 that
// not every process sees). The values are checked by the bench (tb/third_party/
// test_fx_silu.py) against model/fable5_fx.py.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module fx_silu_props (
    input logic clk,
    input logic in_valid,
    input logic out_valid
);

  localparam int unsigned LAT = 7;  // in_valid in cycle t -> out_valid in t + LAT

  logic [3:0] edges_q = '0;  // edges seen, saturating at LAT + 1
  logic [LAT-1:0] hist_q = '0;  // in_valid of the last LAT cycles, newest in bit 0

  always_ff @(posedge clk) begin
    if (edges_q != 4'(LAT + 1)) edges_q <= edges_q + 1'b1;
    hist_q <= {hist_q[LAT-2:0], in_valid};
  end

  always_comb begin
    if (edges_q == 4'(LAT + 1)) begin
      a_valid_delayed : assert (out_valid == hist_q[LAT-1]);
      c_out : cover (out_valid);
      c_gap : cover (!out_valid && hist_q[LAT-2]);
    end
  end

endmodule

bind fx_silu fx_silu_props u_props (.*);
/* verilator lint_on PROCASSINIT */
