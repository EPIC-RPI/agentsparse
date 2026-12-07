// Module:     h8_axis
// Function:   Registered stream stage.
// Golden:     model/snip.py::h8_axis
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data; m_axis [stream]: m_axis_tvalid, m_axis_tready, m_axis_tdata
// Parameters: W

module h8_axis #(
    parameter int W = 8  // width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         m_axis_tvalid,
    input  logic         m_axis_tready,
    output logic [W-1:0] m_axis_tdata
);

  logic valid_d, valid_q;  // output register holds an element
  logic [W-1:0] data_d, data_q;  // output element

  always_comb begin
    in_ready = !valid_q || m_axis_tready;
    valid_d  = valid_q;
    data_d   = data_q;
    if (in_valid && in_ready) begin
      valid_d = 1'b1;
      data_d  = in_data;
    end else if (m_axis_tready) begin
      valid_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_q <= 1'b0;
      data_q  <= '0;
    end else begin
      valid_q <= valid_d;
      data_q  <= data_d;
    end
  end

  assign m_axis_tvalid = valid_q && m_axis_tready;
  assign m_axis_tdata  = data_q;

endmodule
