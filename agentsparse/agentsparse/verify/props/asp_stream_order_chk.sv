// Checker:    asp_stream_order_chk
// Function:   Between an input and an output stream of an order-preserving
//             one-in-one-out stage (a FIFO, a register slice, a pipeline): no element is
//             lost, duplicated, reordered or created, and the stage never holds more
//             than HOLD elements. One element is followed from its input transfer to its
//             output transfer and compared there; in a formal proof the solver picks it
//             (any element, any payload), in simulation a pseudo-random choice does.
//             Compare the output with what the stage makes of an input by binding an
//             expression as in_data (keep_filter: {keep ? in_data : '0, keep}).
// Use:        bind <module> asp_stream_order_chk #(.W($bits(in_data)), .HOLD(DEPTH))
//               u_order_chk (.clk, .rst_n, .in_valid, .in_ready, .in_data,
//                            .out_valid, .out_ready, .out_data);

module asp_stream_order_chk #(
    parameter int unsigned W    = 1,  // payload bits compared
    parameter int unsigned HOLD = 1   // elements the stage holds at most (0: a wire)
) (
    input logic         clk,
    input logic         rst_n,
    input logic         in_valid,
    input logic         in_ready,
    input logic [W-1:0] in_data,
    input logic         out_valid,
    input logic         out_ready,
    input logic [W-1:0] out_data
);

  localparam int unsigned CW = $clog2(HOLD + 2);  // count bits, room for HOLD + 1

  logic in_fire, out_fire;
  logic pick;  // follow the element accepted in this cycle
  logic take;  // it is followed from this cycle
  logic through;  // it leaves in the cycle it enters
  logic [CW-1:0] held_q;  // elements accepted and not yet delivered
  logic [CW-1:0] ahead_q;  // elements still to leave before the followed one
  logic armed_q;  // an element is being followed
  logic [W-1:0] tok_q;  // its payload
  /* verilator lint_off PROCASSINIT */  // starts from a declared value (no reset of its own)
  logic seen_q = 1'b0;  // a reset edge has passed: the counts are defined
  /* verilator lint_on PROCASSINIT */

  assign in_fire  = in_valid && in_ready;
  assign out_fire = out_valid && out_ready;

`ifdef FORMAL
  (* anyseq *) logic choice;  // a free input of the proof
  assign pick = choice;
`else
  logic [15:0] lfsr_q;
  always_ff @(posedge clk) begin
    if (!rst_n) lfsr_q <= 16'hace1;
    else lfsr_q <= {lfsr_q[14:0], lfsr_q[15] ^ lfsr_q[13] ^ lfsr_q[12] ^ lfsr_q[10]};
  end
  assign pick = lfsr_q[0] && lfsr_q[3];
`endif

  assign take    = !armed_q && in_fire && pick;
  assign through = take && held_q == '0 && out_fire;

  always_ff @(posedge clk) seen_q <= seen_q || !rst_n;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      held_q  <= '0;
      armed_q <= 1'b0;
      ahead_q <= '0;
      tok_q   <= '0;
    end else begin
      held_q <= held_q + CW'(in_fire) - CW'(out_fire);
      if (take && !through) begin
        armed_q <= 1'b1;
        tok_q   <= in_data;
        ahead_q <= held_q - CW'(out_fire);
      end else if (armed_q && out_fire) begin
        armed_q <= ahead_q != '0;
        ahead_q <= ahead_q - 1'b1;
      end
    end
  end

  always_comb begin
    if (rst_n && seen_q) begin  // in simulation the start is random until the first reset
      a_no_creation : assert (!out_fire || held_q != '0 || in_fire);
      a_capacity : assert (held_q <= CW'(HOLD));
      if (armed_q && out_fire && ahead_q == '0) a_in_order : assert (out_data == tok_q);
      if (through) a_through : assert (out_data == in_data);
    end
  end

endmodule
