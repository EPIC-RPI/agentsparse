// Module:     tpl_reset_data_flag
// Function:   Lint fixture, hardware-style 1.4 S9 (d): an output register that
//             is reset (only a read-valid flag may be).
// Golden:     model/demo.py::tpl_reset_data_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module tpl_reset_data_flag #(
    parameter int unsigned AW = 10,  // address bits: 2**AW words
    parameter int unsigned DW = 32   // data bits per word
) (
    input  logic            clk,
    input  logic            rst_n,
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
  logic [DW-1:0] rd_out_q;

  always_ff @(posedge clk) begin
    if (wr_en)
      for (int b = 0; b < DW / 8; b++)
        if (wr_be[b]) mem[wr_addr][8*b+:8] <= wr_data[8*b+:8];
    if (rd_en) rd_data_q <= mem[rd_addr];
  end

  always_ff @(posedge clk) begin
    if (!rst_n) rd_out_q <= '0;
    else rd_out_q <= rd_data_q;
  end

  assign rd_data = rd_out_q;
endmodule
