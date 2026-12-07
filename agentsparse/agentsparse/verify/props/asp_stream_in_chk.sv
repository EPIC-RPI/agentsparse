// Checker:    asp_stream_in_chk
// Function:   The valid/ready contract of a stream the bound module RECEIVES (it is the
//             sink). The source's half of the contract (valid held and payload stable
//             while stalled) is an assumption in a formal proof (asp prove) and a check
//             on whatever drives the module in simulation (the testbench, or the parent
//             in a composed design).
// Formal only: with WAIT > 0, the module raises ready within WAIT cycles of valid
//             (asserted; it rests on the FAIR assumptions of the module's output
//             streams), which makes "every element is eventually accepted" a bounded,
//             provable property. Compiled in asp prove's fairness pass only (define
//             ASP_PROVE_FAIR), the pass in which those assumptions hold.
// Use:        bind <module> asp_stream_in_chk #(.W($bits(in_data)), .WAIT(3))
//               u_in_chk (.clk, .rst_n, .valid(in_valid), .ready(in_ready),
//                         .data(in_data));

// A checker's own registers start from declared values (a proof needs a defined first
// state and has no reset of its own); its formal-only parameters are unused in
// simulation.
/* verilator lint_off PROCASSINIT */
/* verilator lint_off UNUSEDPARAM */
module asp_stream_in_chk #(
    parameter int unsigned W    = 1,  // payload bits: every field of the stream but valid
    parameter int unsigned WAIT = 0   // formal: ready within WAIT cycles (0: not checked)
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
  logic [W-1:0] data_q;  // the payload of the previous cycle
  logic live;

  assign live = rst_n && seen_q;

  always_ff @(posedge clk) begin
    seen_q     <= seen_q || !rst_n;
    was_live_q <= live;
    stall_q    <= valid && !ready;
    data_q     <= data;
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
    if (live && was_live_q && stall_q) begin
      m_valid_held : assume (valid);
      m_data_stable : assume (data == data_q);
    end
  end

`ifdef ASP_PROVE_FAIR
  if (WAIT > 0) begin : gen_wait
    logic [$clog2(WAIT+1)-1:0] wait_q = '0;  // cycles valid has waited for ready
    always_ff @(posedge clk) begin
      wait_q <= (!live || !valid || ready) ? '0 : wait_q + 1'b1;
    end
    always_comb begin
      if (live && valid && wait_q == WAIT) a_accepts : assert (ready);
    end
  end
`endif

endmodule
/* verilator lint_on UNUSEDPARAM */
/* verilator lint_on PROCASSINIT */
