// Free-running tasks (ap_ctrl_none) written for tests/test_stall_sim.py:
//   cn_two_copy  two independent ap_fifo copies (x_in -> x_out, y_in -> y_out), one word a
//                cycle each when both sides allow: fed the same words, only the bench's
//                stall draws make their timing differ;
//   cn_axis_late an AXI-Stream stage that passes every word (TLAST cleared) and, LATE
//                cycles after the word that carries TLAST, writes one more word, the sum
//                of the frame, with TLAST: a result that comes long after the others.
`timescale 1ns / 1ps
`default_nettype none
module cn_two_copy (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire [31:0] x_in_dout,
  input  wire        x_in_empty_n,
  output wire        x_in_read,
  output wire [31:0] x_out_din,
  input  wire        x_out_full_n,
  output wire        x_out_write,
  input  wire [31:0] y_in_dout,
  input  wire        y_in_empty_n,
  output wire        y_in_read,
  output wire [31:0] y_out_din,
  input  wire        y_out_full_n,
  output wire        y_out_write
);
  assign x_in_read = ap_rst_n && x_in_empty_n && x_out_full_n;
  assign x_out_write = x_in_read;
  assign x_out_din = x_in_dout;
  assign y_in_read = ap_rst_n && y_in_empty_n && y_out_full_n;
  assign y_out_write = y_in_read;
  assign y_out_din = y_in_dout;
endmodule

module cn_axis_late #(
  parameter LATE = 100
) (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire [15:0] s_TDATA,
  input  wire        s_TLAST,
  input  wire        s_TVALID,
  output wire        s_TREADY,
  output reg  [15:0] m_TDATA,
  output reg         m_TLAST,
  output reg         m_TVALID,
  input  wire        m_TREADY
);
  reg [15:0] sum;
  reg [7:0] wait_q;
  reg pending;
  assign s_TREADY = !pending && (!m_TVALID || m_TREADY);
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin
      m_TVALID <= 1'b0; m_TDATA <= 16'd0; m_TLAST <= 1'b0;
      sum <= 16'd0; wait_q <= 8'd0; pending <= 1'b0;
    end else if (pending) begin
      if (m_TVALID && m_TREADY) m_TVALID <= 1'b0;
      if (wait_q != 8'd0) wait_q <= wait_q - 8'd1;
      else if (!m_TVALID || m_TREADY) begin  // the sum, LATE cycles after the frame
        m_TVALID <= 1'b1; m_TDATA <= sum; m_TLAST <= 1'b1;
        pending <= 1'b0; sum <= 16'd0;
      end
    end else if (s_TREADY) begin
      m_TVALID <= s_TVALID;
      if (s_TVALID) begin
        m_TDATA <= s_TDATA;
        m_TLAST <= 1'b0;
        sum <= sum + s_TDATA;
        if (s_TLAST) begin
          pending <= 1'b1;
          wait_q <= LATE[7:0];
        end
      end
    end
  end
endmodule
`default_nettype wire
