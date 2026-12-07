// Module:     s3_counter_rej
// Function:   Lint fixture: the nearest neighbours of an S3 (v1.3) counter: a step by
//             a signal (an adder), a step of another register, a wrapping counter (a
//             compare and a multiplexer), a clear and a step as two separate `if`s
//             (the later write wins: one assignment per register per path). Each S3
//             line is marked.
// Golden:     model/demo.py::s3_counter_rej
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_counter_rej #(
    parameter int CW   = 8,  // counter width
    parameter int LAST = 9   // wrap value
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          clr,
    input  logic          inc,
    input  logic [CW-1:0] step,
    output logic [CW-1:0] y
);
  logic [CW-1:0] acc_q, cp_q, wr_q, two_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc_q <= '0;
      cp_q  <= '0;
      wr_q  <= '0;
    end else begin
      if (inc) acc_q <= acc_q + step;  // S3
      if (inc) cp_q <= acc_q + 1'b1;  // S3
      if (inc) wr_q <= (wr_q == CW'(LAST)) ? '0 : wr_q + 1'b1;  // S3
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) two_q <= '0;
    else begin
      if (clr) two_q <= '0;
      if (inc) two_q <= two_q + 1'b1;  // S3
    end
  end

  assign y = acc_q ^ cp_q ^ wr_q ^ two_q;
endmodule
