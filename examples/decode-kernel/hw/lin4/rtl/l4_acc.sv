// Module:     l4_acc
// Function:   The row accumulator: a beat with in_first starts the row's sum with its
//             value, every other beat adds its value (ACC_W bits, two's complement); a
//             beat with in_last presents the row's sum on r_acc with its side bits.
// Golden:     model/l4.py::acc_rows
// Latency:    1 cycle from the row's last beat to r_valid; one beat per cycle
// Interfaces: in [valid-only]: in_valid, in_first, in_last, in_side, in_val;
//             row [valid-only]: r_valid, r_acc, r_side (r_acc held until the next beat)
// Parameters: SCL_W, ACC_W, ACC_SIDE_W

`include "params.svh"

module l4_acc #(
    parameter int unsigned SCL_W = `SCL_W,  // addend bits (signed)
    parameter int unsigned ACC_W = `ACC_W,  // accumulator bits
    parameter int unsigned SIDE_W = `ACC_SIDE_W  // side bits presented with the sum
) (
    input logic clk,
    input logic rst_n,

    input logic                     in_valid,
    input logic                     in_first,
    input logic                     in_last,
    input logic        [SIDE_W-1:0] in_side,
    input logic signed [ SCL_W-1:0] in_val,

    output logic                     r_valid,
    output logic signed [ ACC_W-1:0] r_acc,
    output logic        [SIDE_W-1:0] r_side
);

  logic signed [ACC_W-1:0] val_x;  // the addend at the accumulator's width
  logic signed [ACC_W-1:0] acc_d, acc_q;
  logic fin;  // the row's last beat arrives
  logic rv_q;
  logic [SIDE_W-1:0] side_q;

  // a narrower accumulator than the addend (a mutant point) cuts it: the cast says so
  assign val_x = ACC_W'(in_val);
  assign acc_d = in_first ? val_x : acc_q + val_x;
  assign fin   = in_valid && in_last;

  always_ff @(posedge clk) begin
    if (!rst_n) rv_q <= 1'b0;
    else rv_q <= fin;
  end

  always_ff @(posedge clk) begin
    if (in_valid) acc_q <= acc_d;
    if (fin) side_q <= in_side;
  end

  assign r_valid = rv_q;
  assign r_acc   = acc_q;
  assign r_side  = side_q;

endmodule : l4_acc
