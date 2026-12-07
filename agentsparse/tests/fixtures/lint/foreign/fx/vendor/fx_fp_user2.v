// Written for the agentsparse tests: a second file naming the same floating-point core.
module fx_fp_user2 (
    input  wire        clk,
    input  wire [31:0] a,
    output wire [31:0] y
);
  floating_point_v7_1_16 #(.C_LATENCY(4)) u_mul (.aclk(clk), .s_axis_a_tdata(a),
                                                  .m_axis_result_tdata(y));
endmodule
