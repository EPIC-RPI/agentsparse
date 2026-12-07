// Module:     s9_bank_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (c): a register bank of more than
//             1,024 bits, its words reset, declared as one at its declaration.
// Golden:     model/demo.py::s9_bank_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_bank_pass #(
    parameter int unsigned DW    = 32,  // word width
    parameter int unsigned SLOTS = 64   // words (2,048 bits)
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     we,
    input  logic [$clog2(SLOTS)-1:0] waddr,
    input  logic [$clog2(SLOTS)-1:0] raddr,
    input  logic [           DW-1:0] wdata,
    output logic [           DW-1:0] rdata
);
  // register bank: 64 configuration words, each reset
  logic [DW-1:0] regs_q[SLOTS];
  always_ff @(posedge clk) begin
    if (!rst_n) for (int k = 0; k < SLOTS; k++) regs_q[k] <= '0;
    else if (we) regs_q[waddr] <= wdata;
  end

  assign rdata = regs_q[raddr];
endmodule
