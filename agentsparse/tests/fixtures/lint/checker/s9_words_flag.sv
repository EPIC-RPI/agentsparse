// Module:     s9_words_flag
// Function:   Lint fixture: 256-word memories built from flip-flops and registered word
//             by word in three more ways: a generate loop of one always_ff a word (read
//             at an address: 8,192 bits of storage outside a memory module), a struct
//             array copied field by field in a for loop, and a for loop whose bound is
//             a macro on the same line (both whole-array copies of a next state written
//             at an address; the message names the words from the tree, not from the
//             source columns the macro moves).
// Golden:     model/demo.py::s9_words_flag
// Latency:    0 (combinational read)
// Interfaces: see the port list (lint fixture)
// Parameters: none

`define S9W_WORDS (128 + 128)

module s9_words_flag #(
    parameter int unsigned W  = 32,  // word width
    parameter int unsigned AW = 8    // address width (256 words)
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [ W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // words of each memory
  localparam int unsigned HW = W / 2;  // half a word
  typedef struct packed {
    logic [HW-1:0] hi;  // upper half
    logic [HW-1:0] lo;  // lower half
  } ent_t;
  logic [W-1:0] gen_q[WORDS];  // one always_ff a word
  logic [WORDS-1:0] wsel;  // word write enables
  ent_t tab_q[WORDS];  // copied field by field
  ent_t tab_d[WORDS];  // its next contents
  logic [W-1:0] mac_q[WORDS];  // copied in a loop bounded by a macro
  logic [W-1:0] mac_d[WORDS];  // its next contents

  always_comb begin
    for (int i = 0; i < WORDS; i++) wsel[i] = we && (waddr == AW'(i));
    for (int i = 0; i < WORDS; i++) tab_d[i] = tab_q[i];
    for (int i = 0; i < WORDS; i++) mac_d[i] = mac_q[i];
    if (we) tab_d[waddr] = wdata;
    if (we) mac_d[waddr] = wdata;
  end

  for (genvar g = 0; g < WORDS; g++) begin : g_word
    always_ff @(posedge clk) begin
      if (wsel[g]) gen_q[g] <= wdata;  // S9
    end
  end

  always_ff @(posedge clk) begin
    for (int i = 0; i < WORDS; i++) begin
      tab_q[i].hi <= tab_d[i].hi;  // S9
      tab_q[i].lo <= tab_d[i].lo;
    end
    for (int b = 0; b < `S9W_WORDS; b++) mac_q[b] <= mac_d[b];  // S9
  end

  assign rdata = gen_q[raddr] ^ tab_q[raddr] ^ mac_q[raddr];
endmodule
