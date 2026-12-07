// Written for the agentsparse tests: a generated wrapper that names a
// floating-point core and an XPM FIFO, which the vendor's tools provide outside the
// design's files: the foreign profile says so in one note, not a P1 per file.
module fx_fp_user (
    input  wire        clk,
    input  wire [31:0] a,
    output wire [31:0] y
);
  wire [31:0] s;
  floating_point_v7_1_16 #(.C_LATENCY(4)) u_add (.aclk(clk), .s_axis_a_tdata(a),
                                                  .m_axis_result_tdata(s));
  xpm_fifo_sync #(.FIFO_WRITE_DEPTH(16)) u_fifo (.wr_clk(clk), .din(s), .dout(y));
endmodule
