// Module:     l4_slice
// Function:   Cuts a weight code beat into the 64 lanes' 5-bit weight operands: each
//             nibble sign-extended (block rows, the head's high pass) or zero-extended
//             (the head's low pass), or zero for a beat that only ends a row; registered.
// Golden:     model/l4.py::slice_beat
// Latency:    1 cycle from in_valid to out_valid; one beat per cycle, no back-pressure
// Interfaces: in [valid-only]: in_valid, in_data, in_lo, in_zero (lane l's code at
//               in_data[4 l +: 4]);
//             out [valid-only]: out_valid, out_w (lane l's operand at [WQ_W l +: WQ_W])
// Parameters: LANES, WQ_W, BEAT_W

`include "params.svh"

module l4_slice #(
    parameter int unsigned LANES  = `LANES,  // lanes (64 nibbles a beat)
    parameter int unsigned WQ_W   = `WQ_W,   // lane weight operand bits
    parameter int unsigned BEAT_W = `BEAT_W  // beat bits
) (
    input logic clk,
    input logic rst_n,

    input logic              in_valid,
    input logic [BEAT_W-1:0] in_data,
    input logic              in_lo,
    input logic              in_zero,

    output logic                  out_valid,
    output logic [LANES*WQ_W-1:0] out_w
);

  localparam int unsigned NIB_W = BEAT_W / LANES;  // bits of a weight code (4)

  logic [LANES*WQ_W-1:0] w_d, w_q;  // the beat's operands, before and after the register
  logic valid_q;

  for (genvar l = 0; l < LANES; l++) begin : g_lane
    logic [NIB_W-1:0] nib;  // lane l's code
    logic             ext;  // the bit it is extended with
    assign nib = in_data[l*NIB_W+:NIB_W];
    assign ext = !in_lo && nib[NIB_W-1];
    assign w_d[l*WQ_W+:WQ_W] = in_zero ? '0 : {{(WQ_W - NIB_W) {ext}}, nib};
  end

  always_ff @(posedge clk) begin
    if (!rst_n) valid_q <= 1'b0;
    else valid_q <= in_valid;
  end

  always_ff @(posedge clk) begin
    if (in_valid) w_q <= w_d;
  end

  assign out_valid = valid_q;
  assign out_w     = w_q;

endmodule : l4_slice
