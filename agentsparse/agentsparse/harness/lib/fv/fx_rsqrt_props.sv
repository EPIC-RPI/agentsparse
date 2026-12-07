// Properties: fx_rsqrt, vendored unmodified from fable5_llm (asp prove --library fx_rsqrt;
//             live assertions in every simulation that instantiates it). Ours, Apache-2.0.
// prove:      reset=rstn cover_depth=75
// prove:      ROM_FILE=lib:third_party/fable5_llm/rtl/roms/rsqrt_rom.hex
//
// The start/done handshake as the data sheet states it: a start is taken when the unit
// is idle (no job, or the cycle done is high), done is high exactly 31 cycles after a
// taken start and at no other time, a start while busy changes nothing (done still comes
// from the start that was taken), and r_out/e_out hold their values from done until the
// next taken start. The values themselves are checked by the bench
// (tb/third_party/test_fx_rsqrt.py) against model/fable5_fx.py.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module fx_rsqrt_props (
    input logic        clk,
    input logic        rstn,
    input logic        start,
    input logic        done,
    input logic [31:0] r_out,
    input logic signed [7:0] e_out
);

  localparam int unsigned LAT = 31;  // start taken in cycle t -> done in t + LAT

  logic seen_q = 1'b0;  // a reset has passed
  logic busy_q = 1'b0;  // a taken start whose done has not come
  logic [5:0] age_q = '0;  // cycles since that start
  logic held_q = 1'b0;  // a result is on r_out/e_out (done seen, no start taken since)
  logic [31:0] r_q;
  logic signed [7:0] e_q;
  logic live, taken;

  assign live = rstn && seen_q;
  assign taken = start && (!busy_q || done);

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rstn;
    if (!rstn) begin
      busy_q <= 1'b0;
      age_q  <= '0;
      held_q <= 1'b0;
      r_q    <= '0;
      e_q    <= '0;
    end else if (taken) begin
      busy_q <= 1'b1;
      age_q  <= 6'd1;
      held_q <= 1'b0;
    end else begin
      if (done) busy_q <= 1'b0;
      else if (busy_q) age_q <= age_q + 1'b1;
      if (done) begin
        held_q <= 1'b1;
        r_q    <= r_out;
        e_q    <= e_out;
      end
    end
  end

  always_comb begin
    if (live) begin
      a_done_on_time : assert (done == (busy_q && age_q == 6'(LAT)));
      a_result_held : assert (!held_q || (r_out == r_q && e_out == e_q));
      c_done : cover (done);
      c_start_while_busy : cover (start && busy_q && !done);
      c_back_to_back : cover (start && done);
    end
  end

endmodule

bind fx_rsqrt fx_rsqrt_props u_props (.*);
/* verilator lint_on PROCASSINIT */
