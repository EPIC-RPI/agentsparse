// Module:     s9_size_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (c): storage of at most 1,024 bits
//             in all in the module that uses it, written by index: a 16 x 32 register
//             file beside a counter, and a packed 8 x 16 table (640 bits; a note for the
//             packed table).
// Golden:     model/demo.py::s9_size_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_size_pass #(
    parameter int unsigned W  = 32,  // register-file word width
    parameter int unsigned AW = 4    // register-file address width (16 words)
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
  localparam int unsigned WORDS = 1 << AW;  // register-file words
  localparam int unsigned TW = 16;  // table word width
  localparam int unsigned TN = 8;  // table words
  logic [W-1:0] rf[WORDS];
  logic [TN-1:0][TW-1:0] tab;
  logic [W-1:0] count_q;

  always_ff @(posedge clk) begin
    if (we) rf[waddr] <= wdata;
    if (we) tab[waddr[2:0]] <= wdata[TW-1:0];
    if (!rst_n) count_q <= '0;
    else if (we) count_q <= count_q + W'(1);
  end

  assign rdata = rf[raddr] ^ W'(tab[raddr[2:0]]);
  assign count = count_q;
endmodule
