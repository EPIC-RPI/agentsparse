// Module:     s3_memory_ok
// Function:   Lint fixture: S3 (v1.3) storage in a clocked block: a write by index
//             (of data or of a constant) and a registered read of a 4-word memory, a
//             byte lane written in a loop, a registered read of a constant table,
//             unpacked or packed (a ROM), a read of a packed array, a flag vector
//             written at an address. Storage of at most 1,024 bits: no S9.
// Golden:     model/demo.py::s3_memory_ok
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_memory_ok #(
    parameter int W  = 8,  // word width
    parameter int AW = 2   // address width
) (
    input  logic          clk,
    input  logic          we,
    input  logic          re,
    input  logic [   1:0] be,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] rdata,
    output logic [ W-1:0] rom
);
  localparam int WORDS = 1 << AW;  // words of the memory
  localparam logic [W-1:0] TABLE[WORDS] = '{default: '0};  // the constant table
  localparam logic [WORDS-1:0][W-1:0] PTAB = '0;  // a packed constant table
  logic [W-1:0] mem_q[WORDS];
  logic [W-1:0] clr_q[WORDS];
  logic [2*W-1:0] lane_q[WORDS];
  logic [WORDS-1:0][W-1:0] pk;
  logic [WORDS-1:0] seen;
  logic [W-1:0] rd_q, rom_q, prom_q, pk_q;
  logic seen_q;

  always_ff @(posedge clk) begin
    if (we) mem_q[waddr] <= wdata;
    if (re) rd_q <= mem_q[raddr];
    if (we) clr_q[waddr] <= '0;
    for (int b = 0; b < 2; b++) if (be[b]) lane_q[waddr][W*b+:W] <= wdata;
    if (we) pk[waddr] <= wdata;
    if (re) pk_q <= pk[raddr];
    if (we) seen[waddr] <= 1'b1;
    seen_q <= seen[raddr];
  end

  always_ff @(posedge clk) begin
    rom_q  <= TABLE[raddr];
    prom_q <= PTAB[raddr];
  end

  assign rdata = rd_q ^ clr_q[0] ^ lane_q[0][W-1:0] ^ pk_q ^ W'(seen_q);
  assign rom   = rom_q ^ prom_q;
endmodule
