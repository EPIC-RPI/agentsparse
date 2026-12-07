// Properties: asp_histogram (asp prove --library asp_histogram; live assertions in every
//             simulation that instantiates it).
// prove:      N_BINS=4 CNT_W=3
// prove:      N_BINS=5 CNT_W=2
//
// The read port returns, for any bin, the count a plain model keeps from the same inputs:
// 0 after reset and after clear, plus one for every value counted into that bin (modulo
// 2**CNT_W), and 0 for an index past the last bin.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_histogram_props #(
    parameter int unsigned N_BINS = 2,  // bins
    parameter int unsigned CNT_W = 1,  // count bits
    parameter int unsigned MAG_W = 1  // value bits
) (
    input logic             clk,
    input logic             rst_n,
    input logic             clear,
    input logic             in_valid,
    input logic [MAG_W-1:0] in_mag,
    input logic [MAG_W-1:0] rd_bin,
    input logic [CNT_W-1:0] rd_count
);

  logic seen_q = 1'b0;  // a reset has passed: the model's counts are defined
  logic [CNT_W-1:0] model_q[N_BINS];  // the counts a plain model keeps

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    for (int b = 0; b < N_BINS; b++) begin
      if (!rst_n || clear) model_q[b] <= '0;
      else if (in_valid && in_mag == MAG_W'(b)) model_q[b] <= model_q[b] + 1'b1;
    end
  end

  // checked at the clock edge, as the module samples its inputs
  always @(posedge clk) begin
    if (rst_n && seen_q) begin
      c_counted : cover (rd_count != '0);
      if (int'(rd_bin) < int'(N_BINS)) a_count : assert (rd_count == model_q[rd_bin]);
      else a_past_last : assert (rd_count == '0);
    end
  end

endmodule

bind asp_histogram asp_histogram_props #(.N_BINS(N_BINS), .CNT_W(CNT_W), .MAG_W(MAG_W)) u_props (.*);
/* verilator lint_on PROCASSINIT */
