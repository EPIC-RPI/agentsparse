// Module:     s16_hold_pass
// Function:   Lint fixture for the responsibility measures: four registers that each
//             capture an input under an enable, the hold written in the forms other than
//             the default copy, so the module keeps no state of its own and shows one sign
//             only, the long text of this header that exists to reach the eighty word sign
//             on purpose and nothing more than that, said here in plain words. Holds: `x_d
//             = en ? y : x_q`, the reverse, a nested ?:, `else x_d = x_q`, and a fifth
//             register held in its always_ff, `e_q <= en ? b : e_q`.
// Golden:     model/demo.py::s16_hold_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s16_hold_pass #(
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
  logic [W-1:0] e_q;  // captured in the always_ff itself, held by a ?: arm

  always_comb begin
    a_d = en ? a : a_q;
    b_d = !en ? b_q : b;
    c_d = en ? (a[0] ? c : d) : c_q;
    if (en) d_d = d;
    else d_d = d_q;
  end

  always_ff @(posedge clk) e_q <= en ? b : e_q;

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

  assign y = a_q ^ b_q ^ c_q ^ d_q ^ e_q;
endmodule
