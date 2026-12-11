// Module:     l4_hcheck
// Function:   Checks a weight row header (CHOSEN IN U1, U5, U10): magic 0xD4C1, matrix
//             equal to the loaded vector's site, head flag set exactly for matrix 4, row
//             index equal to cfg_port + i cfg_nports for the run's i-th row, layer equal
//             to the run's cfg_layer, d_in (proposed field) equal to the vector's n.
// Golden:     model/l4.py::hcheck
// Latency:    0 (combinational) from hdr_word to hdr_err; the expected row index steps
//             1 cycle after hdr_take
// Interfaces: config [static]: cfg_port, cfg_nports, cfg_layer, site, n64 (the cfg_ inputs
//               read at run_start; site and n64 the loaded vector's, held while a run
//               lasts);
//             events [pulse]: run_start, hdr_take;
//             header [level]: hdr_word -> hdr_err
// Parameters: BEAT_W, PORT_W, SITE_W, N_W, LAYER_W, DIN_W, NCODE_W

`include "params.svh"

module l4_hcheck #(
    parameter int unsigned BEAT_W = `BEAT_W,  // header word bits
    parameter int unsigned PORT_W = `PORT_W,  // port index bits
    parameter int unsigned SITE_W = `SITE_W,  // site and matrix id bits
    parameter int unsigned ROW_W  = `N_W,     // row index bits
    parameter int unsigned LAY_W  = `LAYER_W, // layer bits
    parameter int unsigned DIN_W  = `DIN_W,   // the proposed d_in field's bits
    parameter int unsigned NC_W   = `NCODE_W  // bits of n / 64
) (
    input logic clk,
    input logic rst_n,

    input logic [PORT_W-1:0] cfg_port,
    input logic [PORT_W-1:0] cfg_nports,
    input logic [ LAY_W-1:0] cfg_layer,
    input logic [SITE_W-1:0] site,
    input logic [  NC_W-1:0] n64,

    input logic run_start,
    input logic hdr_take,

    input  logic [BEAT_W-1:0] hdr_word,
    output logic              hdr_err
);

  // the weight row header (decode-kernel contract 3.3)
  localparam int unsigned MAT_LSB = 40;  // [47:40] matrix
  localparam int unsigned HEAD_BIT = 57;  // [57] head
  localparam int unsigned LAY_LSB = 48;  // [55:48] layer
  localparam int unsigned MAGIC_LSB = 80;  // [95:80] magic
  localparam int unsigned DIN_LSB = 96;  // [111:96] d_in (PROPOSED, U10)
  localparam int unsigned COL_SH = 6;  // d_in = 64 * n64
  localparam int unsigned MAGIC_W = 16;
  localparam logic [MAGIC_W-1:0] MAGIC = 16'hD4C1;  // the row magic
  localparam logic [SITE_W-1:0] MAT_HEAD = SITE_W'(4);  // the head's matrix id

  logic [ROW_W-1:0] exp_q, exp_nx, exp_first;  // the row index the next header must carry
  logic [SITE_W-1:0] matrix;
  logic bad_magic, bad_matrix, bad_head, bad_row, bad_layer, bad_din;
  logic [ LAY_W-1:0] lay_q;  // the run's layer
  logic [PORT_W-1:0] nports_q;  // the run's port count
  logic [ DIN_W-1:0] din_want;  // the vector's n as a d_in

  assign exp_first  = ROW_W'(cfg_port);
  assign exp_nx     = exp_q + ROW_W'(nports_q);
  assign matrix     = hdr_word[MAT_LSB+:SITE_W];
  assign bad_magic  = hdr_word[MAGIC_LSB+:MAGIC_W] != MAGIC;
  assign bad_matrix = matrix != site;
  assign bad_head   = hdr_word[HEAD_BIT] != (matrix == MAT_HEAD);
  assign bad_row    = hdr_word[ROW_W-1:0] != exp_q;
  assign din_want   = DIN_W'({n64, {COL_SH{1'b0}}});
  assign bad_layer  = hdr_word[LAY_LSB+:LAY_W] != lay_q;
  assign bad_din    = hdr_word[DIN_LSB+:DIN_W] != din_want;
  assign hdr_err    = bad_magic || bad_matrix || bad_head || bad_row || bad_layer || bad_din;

  always_ff @(posedge clk) begin
    if (run_start) begin
      lay_q    <= cfg_layer;
      nports_q <= cfg_nports;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) exp_q <= '0;
    else if (run_start) exp_q <= exp_first;
    else if (hdr_take) exp_q <= exp_nx;
  end

endmodule : l4_hcheck
