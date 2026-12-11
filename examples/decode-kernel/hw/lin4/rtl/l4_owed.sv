// Module:     l4_owed
// Function:   Counts what a task of the split engine still owes or is owed: up at a
//             grant (a run passed on, a frame allowed in), down at its end (the run's
//             last word out, the frame's last word in); says whether any is outstanding.
// Golden:     model/l4c.py::owed
// Latency:    1 cycle from an event to some
// Interfaces: events [pulse]: inc, dec;
//             state [level]: some (the count is not 0)
// Parameters: RUNQ_W

`include "params.svh"

module l4_owed #(
    parameter int unsigned W = `RUNQ_W  // count bits
) (
    input logic clk,
    input logic rst_n,

    input logic inc,
    input logic dec,

    output logic some
);

  logic [W-1:0] count_q;
  logic up, down;

  assign up   = inc && !dec;
  assign down = dec && !inc;

  always_ff @(posedge clk) begin
    if (!rst_n) count_q <= '0;
    else if (up) count_q <= count_q + W'(1);
    else if (down) count_q <= count_q - W'(1);
  end

  assign some = count_q != '0;

endmodule : l4_owed
