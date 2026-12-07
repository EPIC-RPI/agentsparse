// Module:     mul_exact_p2
// Function:   Exact signed multiplier in the pipelined cell form: operands registered,
//             product registered. Same numbers as mul_exact; it exists so the pipelined
//             side of the cell contract (and the replay core's latency matching) is tested.
// Golden:     model/mul_exact_p2.py::numerical
// Latency:    2 cycles (LATENCY): a, b with in_valid at edge t -> y with out_valid after t+2
// Interfaces: input [valid-only]: in_valid, a, b (no ready: the cell never stalls);
//             output [valid-only]: out_valid, y
// Parameters: none (module parameter W = operand bits; OUT_W = 2*W and LATENCY = 2 derived)

module mul_exact_p2 #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             in_valid,
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic             out_valid,
    output logic [OUT_W-1:0] y
);

  // Stated for the drift check and readers; the stages below implement it.
  /* verilator lint_off UNUSEDPARAM */
  localparam int LATENCY = 2;  // cycles from in_valid to out_valid
  /* verilator lint_on UNUSEDPARAM */

  logic v1_q, v1_d, v2_q, v2_d;  // valid of stage 1 (operands) and stage 2 (product)
  logic [W-1:0] a_q, a_d, b_q, b_d;  // registered operands
  logic [OUT_W-1:0] y_q, y_d;  // registered product

  always_comb begin
    v1_d = in_valid;
    a_d  = a;
    b_d  = b;
    v2_d = v1_q;
    y_d  = $signed(a_q) * $signed(b_q);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v1_q <= 1'b0;
      v2_q <= 1'b0;
    end else begin
      v1_q <= v1_d;
      v2_q <= v2_d;
    end
  end

  always_ff @(posedge clk) begin
    a_q <= a_d;
    b_q <= b_d;
    y_q <= y_d;
  end

  assign out_valid = v2_q;
  assign y         = y_q;

endmodule : mul_exact_p2
