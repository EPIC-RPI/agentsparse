// Module:     asp_rst_bridge
// Function:   The reset of a vendored cell: the unit's synchronous active-low rst_n,
//             registered, as the active-low rst_ni a PULP cell resets asynchronously
//             from. A flop output on rst_ni keeps reset glitch-free and deasserted on a
//             clock edge; combinational logic there (`rst_n & ~soft_reset`) can glitch
//             the cell into reset (lint S15).
// Golden:     model/asp_rst_bridge.py::bridge
// Latency:    1 cycle (rst_n in cycle t -> rst_ni in cycle t+1), registered
// Interfaces: reset in [level]: rst_n (synchronous, active low);
//             reset out [level]: rst_ni (registered, active low)
// Parameters: none

module asp_rst_bridge (
    input  logic clk,
    input  logic rst_n,
    output logic rst_ni
);
  logic rst_d, rst_q;

  assign rst_d = 1'b1;

  always_ff @(posedge clk) begin
    if (!rst_n) rst_q <= 1'b0;
    else rst_q <= rst_d;
  end

  assign rst_ni = rst_q;
endmodule
