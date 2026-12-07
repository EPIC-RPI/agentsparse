// Module:     op_out_gate
// Function:   Between the unit's output stream and the drain: passes beats while the
//             output region has room (out_bytes) and drops the rest (accepted, never
//             written), and marks the drain's last beat (the call's last frame ends, or
//             the region fills), so the drain flushes its final burst exactly once.
// Golden:     model/feed.py::gate
// Latency:    combinational data path; the room flag is registered (1 cycle)
// Interfaces: start (pulse), frames, out_bytes (stable for the call); u_valid/u_ready/
//             u_data/u_last (the unit's output, after the select); d_valid/d_ready/
//             d_data/d_last (to the drain)
// Parameters: BEAT_W, BEAT_BYTES, FRAMES_W, OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_out_gate (
    input logic clk,
    input logic rst_n,

    input logic                        start,
    input logic [    `OP_FRAMES_W-1:0] frames,
    input logic [`OP_OPND_BYTES_W-1:0] out_bytes,

    input  logic                  u_valid,
    output logic                  u_ready,
    input  logic [`MP_BEAT_W-1:0] u_data,
    input  logic                  u_last,

    output logic                  d_valid,
    input  logic                  d_ready,
    output logic [`MP_BEAT_W-1:0] d_data,
    output logic                  d_last
);

  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits
  localparam int unsigned CNT_W = `OP_OPND_BYTES_W;  // beat and frame counter bits

  logic [CNT_W-1:0] beats_q, beats_d;  // output beats seen this call
  logic [`OP_FRAMES_W-1:0] frame_q, frame_d;  // output frames completed this call
  logic [CNT_W-1:0] cap;  // beats that fit the region
  logic room_q, room_d;  // the next beat fits (a register: ready never waits on a compare)
  logic fire;

  assign cap     = out_bytes >> BB_BITS;
  assign d_valid = u_valid && room_q;
  assign u_ready = room_q ? d_ready : 1'b1;  // beyond the region: accept and drop
  assign d_data  = u_data;
  assign d_last  = (u_last && frame_q == frames - `OP_FRAMES_W'(1)) || (beats_q == cap - CNT_W'(1));
  assign fire    = u_valid && u_ready;

  always_comb begin
    beats_d = beats_q;
    frame_d = frame_q;
    room_d  = room_q;
    if (start) begin
      beats_d = '0;
      frame_d = '0;
      room_d  = (cap != '0);
    end else if (fire) begin
      beats_d = beats_q + CNT_W'(1);
      room_d  = (beats_q + CNT_W'(1) < cap);
      if (u_last) frame_d = frame_q + `OP_FRAMES_W'(1);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      beats_q <= '0;
      frame_q <= '0;
      room_q  <= 1'b0;
    end else begin
      beats_q <= beats_d;
      frame_q <= frame_d;
      room_q  <= room_d;
    end
  end

endmodule : op_out_gate
