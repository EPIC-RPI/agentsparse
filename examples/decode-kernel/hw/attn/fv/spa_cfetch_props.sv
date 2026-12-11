// Properties: spa_cfetch (asp prove spa_cfetch; live assertions in every simulation)
// prove:      CENT_CHUNK=4
//
// The command stream keeps the valid/ready contract; busy is its valid; a command is never
// empty (a zero-beat command would never end in asp_burst_cut). The payload checked for
// stability is the command's beats and its page index (the address is the page index
// times D plus the frame's static bases: stable with them, spa_front's register holds them
// until the frame leaves). Assumed: no start while busy (a frame's R1 starts after the
// frame before left the front).

module spa_cfetch_props #(
    parameter int unsigned C_BEATS_W = 1,
    parameter int unsigned FRAME_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic busy,
    input logic c_valid,
    input logic c_ready,
    input logic [C_BEATS_W-1:0] c_beats,
    input logic [FRAME_W-1:0] frame  // the command's page index (pg_q)
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_no_restart : assume (!(start && busy));
      a_busy : assert (busy == c_valid);
      a_not_empty : assert (!c_valid || c_beats != '0);
    end
  end

  asp_stream_out_chk #(.W(FRAME_W + C_BEATS_W), .FAIR(2)) u_c_chk (
      .clk, .rst_n, .valid(c_valid), .ready(c_ready), .data({frame, c_beats})
  );

endmodule

bind spa_cfetch spa_cfetch_props #(.C_BEATS_W($bits(c_beats)), .FRAME_W($bits(pg_q))) u_props (.*, .frame(pg_q));
