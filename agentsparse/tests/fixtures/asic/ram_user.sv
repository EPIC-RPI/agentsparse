// Test design for the memory mapping: the library asp_ram_sdp in two shapes (2**6 x 32
// twice, 2**7 x 16 once) and one asp_fifo, which always stays flops.
module ram_user (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        we,
    input  logic [ 5:0] a,
    input  logic [31:0] d,
    output logic [31:0] q,
    output logic [31:0] q1,
    output logic [15:0] q2,
    output logic        f_valid,
    output logic [ 7:0] f_data
);
  asp_ram_sdp #(.AW(6), .DW(32)) u_ram0 (
      .clk, .wr_en(we), .wr_addr(a), .wr_data(d), .rd_addr(a + 6'd1), .rd_data(q)
  );
  asp_ram_sdp #(.AW(6), .DW(32)) u_ram1 (
      .clk, .wr_en(we), .wr_addr(a), .wr_data(~d), .rd_addr(a), .rd_data(q1)
  );
  asp_ram_sdp #(.AW(7), .DW(16)) u_ram2 (
      .clk, .wr_en(we), .wr_addr({a, 1'b0}), .wr_data(d[15:0]), .rd_addr({a, 1'b1}),
      .rd_data(q2)
  );
  logic       f_ready;
  logic [2:0] f_count;
  asp_fifo #(.WIDTH(8), .DEPTH(4)) u_fifo (
      .clk, .rst_n, .push_valid(we), .push_ready(f_ready), .push_data(d[7:0]),
      .pop_valid(f_valid), .pop_ready(1'b1), .pop_data(f_data), .count(f_count)
  );
endmodule
