// Checker:    asp_stream_out_chk
// Function:   The valid/ready contract of a stream the bound module DRIVES (it is the
//             source): once valid is high without ready, valid stays high and the
//             payload stays unchanged until the transfer; with RESET_LOW, valid is low
//             in the first cycle after a reset. Asserted, in formal proofs (asp prove)
//             and in simulation alike.
// Formal only: the sink withholds ready at most FAIR cycles in a row while valid is
//             high (an assumption on the environment that the bounded acceptance checks
//             of asp_stream_in_chk rest on; FAIR = 0 makes no such assumption). It is
//             compiled only in asp prove's fairness pass (define ASP_PROVE_FAIR), which
//             runs only for a property file with a bounded-acceptance check; every other
//             property is proven without it, under any back-pressure, so a bug that
//             needs more than FAIR stall cycles in a row is not masked. FAIR = 2 is the
//             bound the library's WAIT values are counted against.
// Use:        bind <module> asp_stream_out_chk #(.W($bits({out_data, out_last})))
//               u_out_chk (.clk, .rst_n, .valid(out_valid), .ready(out_ready),
//                          .data({out_data, out_last}));

// A checker's own registers start from declared values (a proof needs a defined first
// state and has no reset of its own); its formal-only parameters are unused in
// simulation.
/* verilator lint_off PROCASSINIT */
/* verilator lint_off UNUSEDPARAM */
module asp_stream_out_chk #(
    parameter int unsigned W         = 1,    // payload bits: every field but valid
    parameter int unsigned FAIR      = 2,    // formal: ready withheld <= FAIR cycles in a row
    parameter bit          RESET_LOW = 1'b1  // valid is low right after reset (0: a wire)
) (
    input logic         clk,
    input logic         rst_n,
    input logic         valid,
    input logic         ready,
    input logic [W-1:0] data
);

  logic seen_q = 1'b0;  // a reset edge has passed: the bound module's state is defined
  logic was_live_q = 1'b0;  // the previous cycle was out of reset with defined state
  logic stall_q;  // the previous cycle held an element that was not taken
  logic in_reset_q = 1'b0;  // the previous cycle was a reset cycle
  logic [W-1:0] data_q;  // the payload of the previous cycle
  logic live;

  assign live = rst_n && seen_q;

  always_ff @(posedge clk) begin
    seen_q     <= seen_q || !rst_n;
    was_live_q <= live;
    stall_q    <= valid && !ready;
    data_q     <= data;
    in_reset_q <= !rst_n;
  end

  // reachability: a proof whose assumptions rule these out would hold vacuously
  // (asp prove runs sby's cover mode on them); in simulation, coverage counts them
  always_comb begin
    if (live) begin
      c_transfer : cover (valid && ready);
      c_stall : cover (valid && !ready);
    end
  end

  always_comb begin
    if (RESET_LOW && rst_n && in_reset_q) a_reset_low : assert (!valid);
    if (live && was_live_q && stall_q) begin
      a_valid_held : assert (valid);
      a_data_stable : assert (data == data_q);
    end
  end

`ifdef ASP_PROVE_FAIR
  if (FAIR > 0) begin : gen_fair
    logic [$clog2(FAIR+1)-1:0] wait_q = '0;  // cycles valid has waited for ready
    always_ff @(posedge clk) begin
      wait_q <= (!live || !valid || ready) ? '0 : wait_q + 1'b1;
    end
    always_comb begin
      if (live && valid && wait_q == FAIR) m_fair : assume (ready);
    end
  end
`endif

endmodule
/* verilator lint_on UNUSEDPARAM */
/* verilator lint_on PROCASSINIT */
