// Properties: asp_fx_stream (asp prove --library asp_fx_stream; live assertions in every
//             simulation that instantiates it).
// prove:      cover_depth=45
// prove:      RSQRT=0 ROM_FILE=lib:third_party/fable5_llm/rtl/roms/recip_rom.hex
// prove:      RSQRT=1 ROM_FILE=lib:third_party/fable5_llm/rtl/roms/rsqrt_rom.hex
//
// Both streams keep the valid/ready contract (the result held unchanged while stalled:
// the wrapped unit's result registers do not move while it is idle); an input is
// accepted within LAT + 2 cycles when the sink withholds ready at most two cycles in a
// row. At most one job is in flight: an input is taken only when none is pending or the
// pending result leaves in the same cycle; no result without a pending job; the result
// appears exactly LAT + 1 cycles after its input (never earlier, never later). The
// unit's datapath is the vendored cell's: its values are checked by the bench
// (tb/asp_fx_stream), not here.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_fx_stream_props #(
    parameter bit RSQRT = 1'b0
) (
    input logic        clk,
    input logic        rst_n,
    input logic        in_valid,
    input logic        in_ready,
    input logic        out_valid,
    input logic        out_ready
);

  localparam int unsigned LAT = RSQRT ? 31 : 22;  // the unit: start in t -> done in t + LAT
  localparam int unsigned AGE_W = 6;  // counts to LAT + 1

  logic seen_q = 1'b0;  // a reset has passed
  logic pend_q = 1'b0;  // an input taken whose result has not left
  logic [AGE_W-1:0] age_q = '0;  // cycles since that input was taken
  logic live, in_fire, out_fire;

  assign live = rst_n && seen_q;
  assign in_fire = in_valid && in_ready;
  assign out_fire = out_valid && out_ready;

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      pend_q <= 1'b0;
      age_q  <= '0;
    end else begin
      if (in_fire) begin
        pend_q <= 1'b1;
        age_q  <= AGE_W'(1);
      end else begin
        if (out_fire) pend_q <= 1'b0;
        if (pend_q && age_q < AGE_W'(LAT + 1)) age_q <= age_q + 1'b1;
      end
    end
  end

  always_comb begin
    if (live) begin
      a_one_in_flight : assert (!in_fire || !pend_q || out_fire);
      a_no_spurious : assert (!out_valid || pend_q);
      a_not_early : assert (!(pend_q && age_q < AGE_W'(LAT + 1)) || !out_valid);
      a_not_late : assert (!(pend_q && age_q == AGE_W'(LAT + 1)) || out_valid);
      c_result : cover (out_fire);
      c_back_to_back : cover (in_fire && out_fire);
    end
  end

endmodule

bind asp_fx_stream asp_stream_in_chk #(.W(54), .WAIT(RSQRT ? 33 : 24)) u_in_chk (.clk, .rst_n, .valid(in_valid), .ready(in_ready), .data({in_v, in_p}));
bind asp_fx_stream asp_stream_out_chk #(.W(40), .FAIR(2)) u_out_chk (.clk, .rst_n, .valid(out_valid), .ready(out_ready), .data({out_r, out_e}));
bind asp_fx_stream asp_fx_stream_props #(.RSQRT(RSQRT)) u_props (.*);
/* verilator lint_on PROCASSINIT */
