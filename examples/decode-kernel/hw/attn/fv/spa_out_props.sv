// Properties: spa_out (asp prove spa_out; live assertions in every simulation)
//
// The row and output streams keep the valid/ready contract; done pulses exactly with the frame's last beat.

module spa_out_props #(
    parameter int unsigned R_ROW_W = 1,
    parameter int unsigned R_DEN_W = 1,
    parameter int unsigned R_QLAST_W = 1,
    parameter int unsigned R_LAST_W = 1,
    parameter int unsigned OUT_DATA_W = 1,
    parameter int unsigned OUT_LAST_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic done,
    input logic r_valid,
    input logic r_ready,
    input logic [R_ROW_W-1:0] r_row,
    input logic [R_DEN_W-1:0] r_den,
    input logic [R_QLAST_W-1:0] r_qlast,
    input logic [R_LAST_W-1:0] r_last,
    input logic out_valid,
    input logic out_ready,
    input logic [OUT_DATA_W-1:0] out_data,
    input logic [OUT_LAST_W-1:0] out_last
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end
  always @(posedge clk) begin  // sampled at the edge, as the module samples its inputs
    if (seen_q && rst_n) begin
      a_done_with_last : assert (done == (out_valid && out_ready && out_last));
    end
  end

  asp_stream_in_chk #(.W($bits({r_row, r_den, r_qlast, r_last}))) u_r_chk (
      .clk, .rst_n, .valid(r_valid), .ready(r_ready), .data({r_row, r_den, r_qlast, r_last})
  );
  asp_stream_out_chk #(.W($bits({out_data, out_last})), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data({out_data, out_last})
  );

endmodule

bind spa_out spa_out_props #(.R_ROW_W($bits(r_row)), .R_DEN_W($bits(r_den)), .R_QLAST_W($bits(r_qlast)), .R_LAST_W($bits(r_last)), .OUT_DATA_W($bits(out_data)), .OUT_LAST_W($bits(out_last))) u_props (.*);
