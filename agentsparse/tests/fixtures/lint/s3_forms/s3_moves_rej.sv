// Module:     s3_moves_rej
// Function:   Lint fixture: the nearest neighbours of S3 (v1.3) named values that are
//             not: a shift register with a logic operator in it, a shift by a signal
//             amount, a select of a combinational vector at a signal index (a
//             multiplexer). A constant load and a move under a nested condition are
//             named and pass. Each S3 line is marked.
// Golden:     model/demo.py::s3_moves_rej
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_moves_rej #(
    parameter int W  = 8,  // data width
    parameter int SW = 3   // shift-amount width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          en,
    input  logic          go,
    input  logic [ W-1:0] a,
    input  logic [SW-1:0] amt,
    output logic [ W-1:0] y
);
  logic [W-1:0] sh_q, bs_q, mx_q, k_q, two_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sh_q <= '0;
    end else if (en) begin
      sh_q <= {sh_q[W-2:0], a[0] ^ a[1]};  // S3
      bs_q <= a >> amt;  // S3
      mx_q <= W'(a[amt]);  // S3
      k_q  <= '1;
      if (go) two_q <= a;
    end
  end

  assign y = sh_q ^ bs_q ^ mx_q ^ k_q ^ two_q;
endmodule
