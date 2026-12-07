// Module:     s9_copy_flag
// Function:   Lint fixture, hardware-style v1.3 S9 (e): whole-array copies through a
//             next-state array that always_comb writes at an address, at sizes below
//             1,024 bits: an 8 x 32 register file (unpacked, copied whole), a packed
//             4 x 8 table copied whole, a 4 x 16 file copied word by word in a loop.
// Golden:     model/demo.py::s9_copy_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_copy_flag #(
    parameter int unsigned W  = 32,  // register-file word width
    parameter int unsigned AW = 3    // register-file address width (8 words)
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // register-file words
  localparam int unsigned TN = 4;  // table words
  localparam int unsigned TW = 8;  // table word width
  localparam int unsigned HW = 16;  // half-word file width
  logic [W-1:0] rf_q[WORDS], rf_d[WORDS];
  logic [TN-1:0][TW-1:0] tab_q, tab_d;
  logic [HW-1:0] hf_q[TN], hf_d[TN];

  always_comb begin
    rf_d  = rf_q;
    tab_d = tab_q;
    for (int i = 0; i < TN; i++) hf_d[i] = hf_q[i];
    if (we) begin
      rf_d[waddr] = wdata;
      tab_d[waddr[1:0]] = wdata[TW-1:0];
      hf_d[waddr[1:0]] = wdata[HW-1:0];
    end
  end

  always_ff @(posedge clk) begin
    rf_q  <= rf_d;  // S9
    tab_q <= tab_d;  // S9
    for (int i = 0; i < TN; i++) hf_q[i] <= hf_d[i];  // S9
  end

  assign rdata = rf_q[raddr] ^ W'(tab_q[raddr[1:0]]) ^ W'(hf_q[raddr[1:0]]);
endmodule
