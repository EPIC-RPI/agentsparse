// Module:     s3_counter_ok
// Function:   Lint fixture: S3 (v1.3) counters, a step by a constant and its clear
//             in one priority chain (the clear wins), a down counter by a parameter
//             step, a lane of counters in a loop, a wrap-free counter with its clear
//             and step in an `else if` chain after the reset, a constant load.
// Golden:     model/demo.py::s3_counter_ok
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_counter_ok #(
    parameter int CW   = 8,  // counter width
    parameter int STEP = 2,  // down-counter step
    parameter int L    = 4   // lanes
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          clr,
    input  logic          inc,
    input  logic          dec,
    output logic [CW-1:0] y
);
  logic [CW-1:0] cnt_q, dn_q, two_q, fl_q;
  logic [CW-1:0] lane_q[L];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cnt_q <= '0;
      dn_q  <= '1;
      fl_q  <= '0;
      for (int i = 0; i < L; i++) lane_q[i] <= '0;
    end else begin
      // one chain: the clear comes first, so a clear on the cycle of an increment
      // clears (tests/test_lint_checker_pairs.py simulates it)
      if (clr) cnt_q <= '0;
      else if (inc) cnt_q <= cnt_q + 1'b1;
      if (dec) dn_q <= dn_q - CW'(STEP);
      if (inc) for (int i = 0; i < L; i++) lane_q[i] <= lane_q[i] + 1'b1;
      if (clr) fl_q <= '1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) two_q <= '0;
    else if (clr) two_q <= '0;
    else if (inc) two_q <= two_q + 1'b1;
  end

  assign y = cnt_q ^ dn_q ^ lane_q[L-1] ^ two_q ^ fl_q;
endmodule
