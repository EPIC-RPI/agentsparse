// Module:     op_active
// Function:   Counts the cycles of a call in which the resident memory port is in use: a
//             read outstanding at the memory (occupancy > 0), a read address offered
//             (ARVALID) or read data offered (RVALID). The condition and the run flag are
//             registered first and counted one cycle later, so the count equals the
//             undelayed one and no compare sits in front of the 64-bit adder.
// Golden:     model/shell.py::active_cycles
// Latency:    2 cycles from a cycle's condition to the count (register, then add)
// Interfaces: clear (pulse at call start: zero the count); run (count only while high);
//             occupancy, arvalid, rvalid (the resident port's state this cycle); count
// Parameters: OCC_W, CNT_W
`include "mp_params.svh"

module op_active (
    input logic clk,
    input logic rst_n,

    input logic                 clear,
    input logic                 run,
    input logic [`MP_OCC_W-1:0] occupancy,
    input logic                 arvalid,
    input logic                 rvalid,

    output logic [`MP_CNT_W-1:0] count
);

  logic act_q, act_d;  // the port was in use in the previous cycle, during the run
  logic [`MP_CNT_W-1:0] cnt_q, cnt_d;

  assign act_d = run && ((occupancy != '0) || arvalid || rvalid);

  always_comb begin
    cnt_d = cnt_q + `MP_CNT_W'(act_q);
    if (clear) cnt_d = '0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      act_q <= 1'b0;
      cnt_q <= '0;
    end else begin
      act_q <= act_d;
      cnt_q <= cnt_d;
    end
  end

  assign count = cnt_q;

endmodule : op_active
