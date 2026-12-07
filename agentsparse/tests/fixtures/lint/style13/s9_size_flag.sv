// Module:     s9_size_flag
// Function:   Lint fixture, hardware-style v1.3 S9 (c): storage of more than 1,024
//             bits in a module that does more than hold it: a 64 x 32 register file
//             beside a counter, a packed 64 x 32 table, and flip-flops written word by
//             word over a generate loop and read at an address.
// Golden:     model/demo.py::s9_size_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_size_flag #(
    parameter int unsigned W  = 32,  // word width
    parameter int unsigned AW = 6    // address width (64 words: 2,048 bits)
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] rdata,
    output logic [ W-1:0] count
);
  localparam int unsigned WORDS = 1 << AW;  // words of each array
  logic [W-1:0] rf[WORDS];
  logic [WORDS-1:0][W-1:0] tab;
  logic [W-1:0] gen_q[WORDS];
  logic [WORDS-1:0] wsel;
  logic [W-1:0] count_q;

  assign wsel = WORDS'(we) << waddr;

  always_ff @(posedge clk) begin
    if (we) rf[waddr] <= wdata;  // S9
    if (we) tab[waddr] <= wdata;  // S9
    if (!rst_n) count_q <= '0;
    else if (we) count_q <= count_q + W'(1);
  end

  for (genvar g = 0; g < WORDS; g++) begin : g_word
    always_ff @(posedge clk) begin
      if (wsel[g]) gen_q[g] <= wdata;  // S9
    end
  end

  assign rdata = rf[raddr] ^ tab[raddr] ^ gen_q[raddr];
  assign count = count_q;
endmodule
