// Written for the agentsparse tests: two modules in one file, as generators write them.
// The first is clean; the second's valid register has no reset (S14 under the foreign
// profile, which checks every module of a file, not only the first).
module gen_two_mods (
    input  wire       clk,
    input  wire       rst,
    input  wire       a_valid,
    output wire       a_ready,
    input  wire [7:0] a_data,
    output wire       b_valid,
    input  wire       b_ready,
    output wire [7:0] b_data
);
  gen_two_mods_stage u_stage (
      .clk(clk), .s_valid(a_valid), .s_ready(a_ready), .s_data(a_data),
      .m_valid(b_valid), .m_ready(b_ready), .m_data(b_data)
  );
  wire unused_rst = rst;
endmodule

module gen_two_mods_stage (
    input  wire       clk,
    input  wire       s_valid,
    output wire       s_ready,
    input  wire [7:0] s_data,
    output reg        m_valid,
    input  wire       m_ready,
    output reg  [7:0] m_data
);
  assign s_ready = !m_valid || m_ready;
  always @(posedge clk) begin
    if (s_ready) begin
      m_valid <= s_valid;
      m_data  <= s_data;
    end
  end
endmodule
