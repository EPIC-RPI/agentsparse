// A FIFO with the port names of Vitis HLS's channel FIFOs (if_full_n, if_empty_n, ...),
// written for the stall harness's tests (tests/test_stall_sim.py): DEPTH words, the head
// word on if_dout while if_empty_n is high, if_num_data_valid its occupancy.
`timescale 1ns / 1ps
`default_nettype none
module cn_fifo #(
  parameter DATA_WIDTH = 32,
  parameter DEPTH      = 2
) (
  input  wire                  clk,
  input  wire                  reset,
  output wire                  if_full_n,
  input  wire                  if_write,
  input  wire [DATA_WIDTH-1:0] if_din,
  output wire                  if_empty_n,
  input  wire                  if_read,
  output wire [DATA_WIDTH-1:0] if_dout,
  output wire [7:0]            if_num_data_valid
);
  reg [DATA_WIDTH-1:0] mem[0:DEPTH-1];
  reg [7:0] count, rd, wr;
  wire do_w = if_write && (count < DEPTH);
  wire do_r = if_read && (count != 0);
  always @(posedge clk) begin
    if (reset) begin
      count <= 8'd0;
      rd    <= 8'd0;
      wr    <= 8'd0;
    end else begin
      if (do_w) begin
        mem[wr] <= if_din;
        wr <= (wr == DEPTH - 1) ? 8'd0 : wr + 8'd1;
      end
      if (do_r) rd <= (rd == DEPTH - 1) ? 8'd0 : rd + 8'd1;
      count <= count + {7'd0, do_w} - {7'd0, do_r};
    end
  end
  assign if_full_n = count < DEPTH;
  assign if_empty_n = count != 8'd0;
  assign if_dout = mem[rd];
  assign if_num_data_valid = count;
endmodule
`default_nettype wire
