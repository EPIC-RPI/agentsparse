// Module:     tpl_flag_other_flag
// Function:   Lint fixture, hardware-style 1.4 S9 (d): a flag loaded from the
//             write enable, which is no read-valid flag.
// Golden:     model/demo.py::tpl_flag_other_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module tpl_flag_other_flag #(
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
    output logic            wr_seen
);
  localparam int unsigned WORDS = 2 ** AW;  // number of words
  logic [DW-1:0] mem[WORDS];
  logic [DW-1:0] rd_data_q;
  logic wr_seen_q;

  always_ff @(posedge clk) begin
    if (wr_en)
      for (int b = 0; b < DW / 8; b++)
        if (wr_be[b]) mem[wr_addr][8*b+:8] <= wr_data[8*b+:8];
    if (rd_en) rd_data_q <= mem[rd_addr];
    wr_seen_q <= wr_en;
  end

  assign rd_data = rd_data_q;
  assign wr_seen = wr_seen_q;
endmodule
