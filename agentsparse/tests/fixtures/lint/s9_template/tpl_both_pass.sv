// Module:     tpl_both_pass
// Function:   Lint fixture, hardware-style 1.4 S9 (d): an output register and
//             a read-valid flag per stage, unreset.
// Golden:     model/demo.py::tpl_both_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module tpl_both_pass #(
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
    output logic [  DW-1:0] rd_data,
    output logic            rd_valid
);
  localparam int unsigned WORDS = 2 ** AW;  // number of words
  logic [DW-1:0] mem[WORDS];
  logic [DW-1:0] rd_data_q;
  logic [DW-1:0] rd_out_q;
  logic rd_v1_q, rd_v2_q;

  always_ff @(posedge clk) begin
    if (wr_en)
      for (int b = 0; b < DW / 8; b++)
        if (wr_be[b]) mem[wr_addr][8*b+:8] <= wr_data[8*b+:8];
    if (rd_en) rd_data_q <= mem[rd_addr];
    rd_out_q <= rd_data_q;
    rd_v1_q  <= rd_en;
    rd_v2_q  <= rd_v1_q;
  end

  assign rd_data  = rd_out_q;
  assign rd_valid = rd_v2_q;
endmodule
