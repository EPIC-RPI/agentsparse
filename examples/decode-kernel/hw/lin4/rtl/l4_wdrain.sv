// Module:     l4_wdrain
// Function:   Reads every weight frame to its last beat (REVISED K1: the kernel
//             contract's 3.9 read rule): passes beats to row control, and after a run
//             that ended before the frame's last beat (cut) takes and drops the rest of
//             the frame, so the next run starts at the next frame.
// Golden:     model/l4.py::wdrain
// Latency:    0 (combinational) while passing; from the cycle after cut, one beat dropped
//             per cycle until the frame's last
// Interfaces: up [stream]: u_valid, u_ready, u_data, u_last;
//             down [stream]: d_valid, d_ready, d_data, d_last;
//             cut [pulse]: cut (the run ended with the beat taken in this cycle,
//               before the frame's last: always with a handshake, so no beat offered on
//               down is withdrawn)
// Parameters: BEAT_W

`include "params.svh"

module l4_wdrain #(
    parameter int unsigned BEAT_W = `BEAT_W  // beat bits
) (
    input logic clk,
    input logic rst_n,

    input  logic              u_valid,
    output logic              u_ready,
    input  logic [BEAT_W-1:0] u_data,
    input  logic              u_last,

    output logic              d_valid,
    input  logic              d_ready,
    output logic [BEAT_W-1:0] d_data,
    output logic              d_last,

    input logic cut
);

  logic drop_q;  // dropping the rest of a frame
  logic tail_end;  // the frame's last beat is dropped in this cycle

  assign tail_end = drop_q && u_valid && u_last;
  assign d_valid  = u_valid && !drop_q;
  assign u_ready  = drop_q || d_ready;
  assign d_data   = u_data;
  assign d_last   = u_last;

  always_ff @(posedge clk) begin
    if (!rst_n) drop_q <= 1'b0;
    else if (cut) drop_q <= 1'b1;
    else if (tail_end) drop_q <= 1'b0;
  end

endmodule : l4_wdrain
