// A task with a ROM written for tests/test_stall_sim.py, in the shape Vitis HLS writes one:
// $readmemh of a .dat file named without a directory, read from the simulator's working
// directory. For each input word, one output word: the input plus rom[input & 3].
`timescale 1ns / 1ps
`default_nettype none
module cn_rom (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire [31:0] in_dout,
  input  wire        in_empty_n,
  output wire        in_read,
  output wire [31:0] out_din,
  input  wire        out_full_n,
  output wire        out_write
);
  reg [31:0] rom [0:3];
  initial $readmemh("cn_rom_tbl.dat", rom);
  assign in_read = in_empty_n && out_full_n;
  assign out_write = in_empty_n && out_full_n;
  assign out_din = in_dout + rom[in_dout[1:0]];
endmodule
`default_nettype wire
