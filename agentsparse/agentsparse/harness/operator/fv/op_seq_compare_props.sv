// Properties: op_seq_compare (asp prove --harness operator op_seq_compare)
// prove:      depth=24 cover_depth=72
//
// The compare answers each go exactly once and within a bounded time (3 or 4 cycles per
// configuration word: the lookahead never outlasts it); it stores words only while it
// runs, each word at most once and in walk order (rising shadow index, the order the
// issue writes them) and within the walk's words; a BAD_INDEX answer stores nothing. The step's side is assumed (one go at a time,
// the record held while it runs).

`include "op_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_compare_chk #(
    parameter int unsigned SH_AW = 5,
    parameter int unsigned N_SH  = 19
) (
    input logic             clk,
    input logic             rst_n,
    input logic             go,
    input logic [    255:0] rec,
    input logic             busy,
    input logic             done_valid,
    input logic [      3:0] done_err,
    input logic             sh_set_en,
    input logic [SH_AW-1:0] sh_idx
);
  localparam int unsigned BOUND = 4 * N_SH + 4;  // cycles from go to the answer at most
  logic seen_q = 1'b0;  // a reset has passed
  logic act_q = 1'b0;  // a go not yet answered
  logic set_q = 1'b0;  // a word stored since go
  logic [SH_AW-1:0] last_q = '0;  // the index stored last
  logic [7:0] cyc_q = '0;  // cycles since go
  logic [255:0] rec_q = '0;  // the record at go
  logic live;
  assign live = rst_n && seen_q;
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) {act_q, set_q, cyc_q} <= '0;
    else begin
      if (go) {act_q, set_q, cyc_q, rec_q} <= {1'b1, 1'b0, 8'd0, rec};
      else if (act_q && cyc_q != '1) cyc_q <= cyc_q + 8'd1;
      if (done_valid) act_q <= 1'b0;
      if (sh_set_en) {set_q, last_q} <= {1'b1, sh_idx};
    end
  end
  always @(posedge clk) begin
    if (live) begin
      m_one_go : assume (!go || (!act_q && !busy));
      m_record_held : assume (!act_q || go || rec == rec_q);
      a_answer_once : assert (!done_valid || act_q);
      a_bounded : assert (!act_q || cyc_q <= BOUND);
      a_set_while_busy : assert (!sh_set_en || busy);
      a_in_order : assert (!(sh_set_en && set_q && act_q) || sh_idx > last_q);
      a_index_none : assert (!(done_valid && done_err == 4'd3) || !set_q);
      a_index_range : assert (!sh_set_en || 32'(sh_idx) < N_SH);
      c_done : cover (done_valid && done_err == '0 && set_q);
      c_skip : cover (done_valid && done_err == '0 && !set_q);
    end
  end
endmodule

bind op_seq_compare op_seq_compare_chk #(.SH_AW(SH_AW), .N_SH(7 + 3 * `OP_N_OPND + 9 * N_ENG)) u_chk (.clk, .rst_n, .go, .rec, .busy, .done_valid, .done_err, .sh_set_en, .sh_idx);
