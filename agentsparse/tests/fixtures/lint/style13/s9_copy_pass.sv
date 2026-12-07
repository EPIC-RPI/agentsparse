// Module:     s9_copy_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (e): the files of s9_copy_flag
//             written by index; a delay line of words read at a tap (registered word
//             by word, never written at an address); a vector of flags copied through
//             a next state (single bits are no array of words).
// Golden:     model/demo.py::s9_copy_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_copy_pass #(
    parameter int unsigned W  = 32,  // register-file word width
    parameter int unsigned AW = 3    // register-file address width (8 words)
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] rdata,
    output logic          flag
);
  localparam int unsigned WORDS = 1 << AW;  // register-file words
  localparam int unsigned TN = 4;  // table words
  localparam int unsigned TW = 8;  // table word width
  logic [W-1:0] rf[WORDS];
  logic [TN-1:0][TW-1:0] tab;
  logic [TW-1:0] dl_q[TN];
  logic [WORDS-1:0] vld_q, vld_d;

  always_comb begin
    vld_d = vld_q;
    if (we) vld_d[waddr] = 1'b1;
  end

  always_ff @(posedge clk) begin
    if (we) rf[waddr] <= wdata;
    if (we) tab[waddr[1:0]] <= wdata[TW-1:0];
    dl_q[0] <= wdata[TW-1:0];
    for (int i = 1; i < TN; i++) dl_q[i] <= dl_q[i-1];
    if (!rst_n) vld_q <= '0;
    else vld_q <= vld_d;
  end

  assign rdata = rf[raddr] ^ W'(tab[raddr[1:0]]) ^ W'(dl_q[raddr[1:0]]);
  assign flag  = vld_q[raddr];
endmodule
