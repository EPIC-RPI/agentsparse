// Module:     s16_hold_flag
// Function:   Lint fixture for the responsibility measures: four registers that each
//             capture an input under an enable, the hold written in the forms other than
//             the default copy, so the module keeps no state of its own and shows one sign
//             only, the long text of this header that exists to reach the eighty word sign
//             on purpose and nothing more than that, said here in plain words. Here each
//             register also reads itself in its taken arm, and a fifth reads itself
//             only through the condition of its ?: (s_q == 0): five real state groups.
// Golden:     model/demo.py::s16_hold_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s16_hold_flag #(
    parameter int unsigned W = 8  // value width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         en,
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    input  logic [W-1:0] c,
    input  logic [W-1:0] d,
    output logic [W-1:0] y
);
  logic [W-1:0] a_q, a_d, b_q, b_d, c_q, c_d, d_q, d_d;  // the four registers
  logic [W-1:0] s_q, s_d;  // reads itself only through the ?: condition

  always_comb begin
    a_d = en ? a_q + a : a_q;
    b_d = !en ? b_q : b_q ^ b;
    c_d = en ? (a[0] ? c_q - c : d) : c_q;
    if (en) d_d = d_q + W'(1);
    else d_d = d_q;
    s_d = (s_q == '0 && en) ? W'(1) : s_q;
  end

  always_ff @(posedge clk) s_q <= s_d;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      a_q <= '0;
      b_q <= '0;
      c_q <= '0;
      d_q <= '0;
    end else begin
      a_q <= a_d;
      b_q <= b_d;
      c_q <= c_d;
      d_q <= d_d;
    end
  end

  assign y = a_q ^ b_q ^ c_q ^ d_q ^ s_q;
endmodule
