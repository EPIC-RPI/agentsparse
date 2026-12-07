// An AXI-Stream stage with Vitis HLS's port names and no block control (ap_ctrl_none),
// written for tests/test_stall_sim.py: m = s + k with TLAST carried, through one output
// register (s_TREADY while the register is empty or being drained).
`timescale 1ns / 1ps
`default_nettype none
module cn_axis_add (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire [15:0] s_TDATA,
  input  wire        s_TLAST,
  input  wire        s_TVALID,
  output wire        s_TREADY,
  output reg  [15:0] m_TDATA,
  output reg         m_TLAST,
  output reg         m_TVALID,
  input  wire        m_TREADY,
  input  wire [15:0] k
);
  assign s_TREADY = !m_TVALID || m_TREADY;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin
      m_TVALID <= 1'b0;
      m_TDATA <= 16'd0;
      m_TLAST <= 1'b0;
    end else if (s_TREADY) begin
      m_TVALID <= s_TVALID;
      if (s_TVALID) begin
        m_TDATA <= s_TDATA + k;
        m_TLAST <= s_TLAST;
      end
    end
  end
endmodule
`default_nettype wire
