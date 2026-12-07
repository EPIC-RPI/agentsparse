// Written for the agentsparse tests: vendor IP and a design module that no file holds:
// the missing design module is an error of the design, so P1 is reported.
module fx_fp_mixed (
    input  wire        clk,
    input  wire [31:0] a,
    output wire [31:0] y
);
  wire [31:0] s;
  floating_point_v7_1_16 u_add (.aclk(clk), .s_axis_a_tdata(a), .m_axis_result_tdata(s));
  fx_missing_stage u_stage (.clk(clk), .d(s), .q(y));
endmodule
