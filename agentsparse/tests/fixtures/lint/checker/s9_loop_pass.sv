// Module:     s9_loop_pass
// Function:   Lint fixture: arrays registered word by word in a for loop that are no
//             S9 finding: 32 lanes of a pipeline (no word is read or written at a
//             signal index); beside them a 16 x 8 register file written by index (128
//             bits, at most 1,024: v1.3 S9 lets the using module keep it).
// Golden:     model/demo.py::s9_loop_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_loop_pass #(
    parameter int unsigned W     = 8,   // word and lane width
    parameter int unsigned LANES = 32,  // pipeline lanes
    parameter int unsigned AW    = 4    // register-file address width (16 words)
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic [LANES*W-1:0] a,
    output logic [LANES*W-1:0] y,
    input  logic               we,
    input  logic [     AW-1:0] waddr,
    input  logic [      W-1:0] wdata,
    input  logic [     AW-1:0] raddr,
    output logic [      W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // register-file words
  logic [W-1:0] lane_q[LANES];  // lane values
  logic [W-1:0] lane_d[LANES];  // next lane values
  logic [W-1:0] rf_q  [WORDS];  // register file

  always_comb begin
    for (int i = 0; i < LANES; i++) begin
      lane_d[i] = a[W*i+:W];
      y[W*i+:W] = lane_q[i];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int i = 0; i < LANES; i++) lane_q[i] <= '0;
      for (int i = 0; i < WORDS; i++) rf_q[i] <= '0;
    end else begin
      for (int i = 0; i < LANES; i++) lane_q[i] <= lane_d[i];
      if (we) rf_q[waddr] <= wdata;
    end
  end

  assign rdata = rf_q[raddr];
endmodule
