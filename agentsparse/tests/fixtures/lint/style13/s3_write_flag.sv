// Module:     s3_write_flag
// Function:   Lint fixture, hardware-style v1.3 S3 (f): two statements of one path
//             write the same register. The counter of two separate `if`s (the increment
//             silently beats the clear), a default then an override, a whole register
//             and its slice, two writes of one table at two addresses.
// Golden:     model/demo.py::s3_write_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_write_flag #(
    parameter int unsigned W  = 8,  // data width
    parameter int unsigned AW = 2   // table address width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          clr,
    input  logic          inc,
    input  logic          c,
    input  logic          we,
    input  logic          wo,
    input  logic [AW-1:0] wa,
    input  logic [AW-1:0] wb,
    input  logic [ W-1:0] a,
    output logic [ W-1:0] y
);
  localparam int unsigned WORDS = 1 << AW;  // table words
  logic [W-1:0] cnt_q, ov_q, sl_q;
  logic [W-1:0] tab[WORDS];

  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else begin
      if (clr) cnt_q <= '0;
      if (inc) cnt_q <= cnt_q + W'(1);  // S3
    end
  end

  always_ff @(posedge clk) begin
    ov_q <= '0;
    if (c) ov_q <= a;  // S3
    sl_q <= a;
    if (c) sl_q[0] <= 1'b0;  // S3
  end

  always_ff @(posedge clk) begin
    if (we) tab[wa] <= a;
    if (wo) tab[wb] <= a;  // S3
  end

  assign y = cnt_q ^ ov_q ^ sl_q ^ tab[0];
endmodule
