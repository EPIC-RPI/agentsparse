// Module:     reset
// Function:   Lint fixture (v1.3 S3 e, S5): the reset by S5's list only: a data block whose
//             first condition only contains a reset word is no reset; an active-high test
//             of rst_n is a finding; the reset branch loads slices, concatenations and
//             constant words.
// Golden:     model/demo.py::reset
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module reset (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       rst_done,
    input  logic       reset_req,
    input  logic [7:0] d,
    output logic [7:0] y
);
  logic [7:0] a_q, b_q, e_q, x_q, p_q, q_q;
  logic [7:0] m_q[4];
  always_ff @(posedge clk) begin
    if (!rst_done) a_q <= '0;
    else a_q <= d;
  end
  always_ff @(posedge clk) begin
    if (!reset_req) b_q <= d;
  end
  always_ff @(posedge clk) begin
    if (rst_n) e_q <= '0;  // S5
    else e_q <= d;
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      x_q[3:0] <= '0;
      {p_q, q_q} <= '0;
      m_q[0] <= '0;
      m_q[1] <= '0;
    end else begin
      x_q <= d;
      p_q <= d;
      q_q <= d;
      for (int i = 0; i < 2; i++) m_q[i] <= d;
    end
  end
  assign y = a_q ^ b_q ^ e_q ^ x_q ^ p_q ^ q_q ^ m_q[0] ^ m_q[1];
endmodule
