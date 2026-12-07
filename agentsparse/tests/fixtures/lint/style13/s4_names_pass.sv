// Module:     s4_names_pass
// Function:   Lint fixture, hardware-style v1.3 S4: a stage register loaded from a named
//             value needs no `_d`; a register with a next-state signal pairs its stem;
//             storage written at an address is named for what it holds, no suffix.
// Golden:     model/demo.py::s4_names_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s4_names_pass #(
    parameter int unsigned W  = 8,  // data width
    parameter int unsigned AW = 3   // address width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] a,
    input  logic [ W-1:0] b,
    output logic [ W-1:0] y
);
  localparam int unsigned WORDS = 1 << AW;  // register-file words
  logic [W-1:0] prod, s1_prod_q, acc_q, acc_d;
  logic [W-1:0] rf[WORDS];

  assign prod = a & b;
  assign acc_d = acc_q ^ s1_prod_q;

  always_ff @(posedge clk) begin
    s1_prod_q <= prod;
    if (we) rf[waddr] <= a;
    if (!rst_n) acc_q <= '0;
    else acc_q <= acc_d;
  end

  assign y = acc_q ^ rf[raddr];
endmodule
