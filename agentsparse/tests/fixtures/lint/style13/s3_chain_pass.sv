// Module:     s3_chain_pass
// Function:   Lint fixture, hardware-style v1.3 S3: clocked blocks that only say when a
//             register loads and from which named value: a counter cleared and stepped
//             in one priority chain, a stage under a nested enable, a negated and a
//             one-bit condition, a soft reset as a named condition deeper in a chain,
//             constant loads, a byte-lane loop, a reset-free data chain beside the reset
//             chain.
// Golden:     model/demo.py::s3_chain_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_chain_pass #(
    parameter int unsigned CW = 8,  // counter width
    parameter int unsigned W  = 16  // data width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          clr,
    input  logic          inc,
    input  logic          in_ready,
    input  logic          in_valid,
    input  logic          hold,
    input  logic          soft_reset,
    input  logic [   1:0] be,
    input  logic [ W-1:0] prod,
    output logic [CW-1:0] y,
    output logic [ W-1:0] z
);
  logic [CW-1:0] cnt_q;
  logic s1_valid_q, flag_q;
  logic [W-1:0] s1_prod_q, lanes_q, data_q;

  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else if (clr) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + CW'(1);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s1_valid_q <= 1'b0;
      flag_q     <= 1'b0;
    end else if (in_ready) begin
      s1_valid_q <= in_valid;
      if (in_valid) s1_prod_q <= prod;
    end else if (soft_reset) begin
      flag_q <= 1'b0;
    end else if (!hold) begin
      flag_q <= 1'b1;
    end
    if (be[0]) data_q <= prod;
    else data_q <= '1;
  end

  always_ff @(posedge clk) begin
    for (int b = 0; b < W / 8; b++) if (be[b]) lanes_q[8*b+:8] <= prod[8*b+:8];
  end

  assign y = cnt_q ^ CW'(s1_valid_q) ^ CW'(flag_q);
  assign z = s1_prod_q ^ lanes_q ^ data_q;
endmodule
