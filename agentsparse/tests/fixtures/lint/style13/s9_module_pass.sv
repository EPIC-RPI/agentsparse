// Module:     s9_module_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (d): a memory module in the
//             inference template, 1024 x 32 bits: one write with byte enables under a
//             write enable, one registered read under a read enable, nothing else.
// Golden:     model/demo.py::s9_module_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_module_pass #(
    parameter int unsigned AW = 10,  // address bits: 2**AW words
    parameter int unsigned DW = 32   // data bits per word
) (
    input  logic            clk,
    input  logic            wr_en,
    input  logic [DW/8-1:0] wr_be,
    input  logic [  AW-1:0] wr_addr,
    input  logic [  DW-1:0] wr_data,
    input  logic            rd_en,
    input  logic [  AW-1:0] rd_addr,
    output logic [  DW-1:0] rd_data
);
  localparam int unsigned WORDS = 2 ** AW;  // number of words
  logic [DW-1:0] mem[WORDS];
  logic [DW-1:0] rd_data_q;

  always_ff @(posedge clk) begin
    if (wr_en)
      for (int b = 0; b < DW / 8; b++)
        if (wr_be[b]) mem[wr_addr][8*b+:8] <= wr_data[8*b+:8];
    if (rd_en) rd_data_q <= mem[rd_addr];
  end

  assign rd_data = rd_data_q;
endmodule
