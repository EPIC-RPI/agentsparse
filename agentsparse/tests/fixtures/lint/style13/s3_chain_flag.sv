// Module:     s3_chain_flag
// Function:   Lint fixture, hardware-style v1.3 S3: clocked blocks that compute: a
//             condition that is an expression, a value that is a sum, a mux and a
//             compare, a `case` in always_ff, a reset test that is not first, a bit of a
//             vector read at a signal index, a storage word written inside a
//             concatenation, an address computed from a signal.
// Golden:     model/demo.py::s3_chain_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_chain_flag #(
    parameter int unsigned W  = 8,  // data width
    parameter int unsigned AW = 2   // address width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          a,
    input  logic          b,
    input  logic          en,
    input  logic [   1:0] sel,
    input  logic [AW-1:0] addr,
    input  logic [ W-1:0] d,
    output logic [ W-1:0] y
);
  localparam int unsigned WORDS = 1 << AW;  // words of the table
  logic [W-1:0] acc_q, sum_q, mx_q, eq_q, cs_q, r_q, bit_q, cat_q, ad_q;
  logic [W-1:0] tab[WORDS];

  always_ff @(posedge clk) begin
    if (!rst_n) acc_q <= '0;
    else if (a && b) acc_q <= d;  // S3
  end

  always_ff @(posedge clk) begin
    if (en) mx_q <= a ? d : '0;  // S3
    if (en) eq_q <= W'(d == '0);  // S3
    if (en) sum_q <= sum_q + d;  // S3
  end

  always_ff @(posedge clk) begin
    case (sel)  // S3
      2'd0: cs_q <= d;
      default: cs_q <= '0;
    endcase
  end

  always_ff @(posedge clk) begin
    if (en) begin
      if (!rst_n) r_q <= '0;  // S3
      else r_q <= d;
    end
  end

  always_ff @(posedge clk) begin
    if (en) bit_q <= W'(d[addr]);  // S3
    if (en) {tab[addr], cat_q} <= {d, d};  // S3
    else if (a) tab[addr+1'b1] <= d;  // S3
    ad_q <= tab[0];
  end

  assign y = acc_q ^ sum_q ^ mx_q ^ eq_q ^ cs_q ^ r_q ^ bit_q ^ cat_q ^ ad_q;
endmodule
