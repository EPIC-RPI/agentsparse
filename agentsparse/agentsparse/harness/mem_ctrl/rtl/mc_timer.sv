// Module:     mc_timer
// Function:   One DRAM timing constraint of N clocks: after the command that starts it,
//             ok is low until N cycles have passed. ok_next says whether ok will be high
//             in the next cycle if the commands pending now (pend) issue.
// Golden:     model/timers.py::timer_trace
// Latency:    1 cycle (start in cycle t: ok low in cycles t+1 .. t+N-1, high from t+N)
// Interfaces: start (the command issued now), pend (a command that may issue now: a
//             superset of start; no handshake) -> ok, ok_next (levels)
// Parameters: none (module parameter N, the constraint in clocks, set by each instance)
//
// Design follows Ramulator 2.1's timing check ("cycle >= last command + latency"),
// turned into a down-counter per constraint. ok_next is what the pipelined scheduler
// decides on: it picks a cycle ahead, so it asks about the cycle its pick will issue in.

module mc_timer #(
    parameter int unsigned N = 2  // the constraint in clocks
) (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic pend,
    output logic ok,
    output logic ok_next
);

  localparam int unsigned W = (N > 2) ? $clog2(N) : 1;  // bits that hold N-1
  localparam logic [W-1:0] LOAD = (N > 1) ? W'(N - 1) : '0;  // cycles ok stays low

  logic [W-1:0] left_q, left_d;  // cycles until ok

  assign ok      = (left_q == '0);
  assign ok_next = pend ? (LOAD == '0) : (left_q == '0 || left_q == W'(1));

  always_comb begin
    left_d = (left_q != '0) ? left_q - W'(1) : '0;
    if (start) left_d = LOAD;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) left_q <= '0;
    else left_q <= left_d;
  end

endmodule : mc_timer
