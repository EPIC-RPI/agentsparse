// Module:     tst_lanes
// Function:   N lanes, each one register stage that adds its lane number plus one to every
//             word; last passes through.
// Golden:     none (structural)
// Latency:    1 cycle (a register stage per lane)
// Interfaces: lanes [stream x N]: l_valid, l_ready, l_data, l_last (stream k: bit k of
//               l_valid, l_ready, l_last and [k*32 +: 32] of l_data);
//             outs [stream x N]: m_valid, m_ready, m_data, m_last
// Parameters: N

module tst_lanes #(
    parameter int N = 2
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic [   N-1:0] l_valid,
    output logic [   N-1:0] l_ready,
    input  logic [N*32-1:0] l_data,
    input  logic [   N-1:0] l_last,
    output logic [   N-1:0] m_valid,
    input  logic [   N-1:0] m_ready,
    output logic [N*32-1:0] m_data,
    output logic [   N-1:0] m_last
);
  for (genvar k = 0; k < N; k++) begin : g_lane
    logic [31:0] d_q;
    logic        l_q;
    assign l_ready[k]       = !m_valid[k] || m_ready[k];
    assign m_data[k*32+:32] = d_q;
    assign m_last[k]        = l_q;
    always_ff @(posedge clk) begin
      if (!rst_n) m_valid[k] <= 1'b0;
      else if (l_ready[k]) m_valid[k] <= l_valid[k];
    end
    always_ff @(posedge clk) begin
      if (l_ready[k] && l_valid[k]) begin
        d_q <= l_data[k*32+:32] + 32'(k + 1);
        l_q <= l_last[k];
      end
    end
  end
endmodule
