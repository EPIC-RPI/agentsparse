// Module:     ak_gtap
// Function:   Passes the input frames to op_spa beat for beat and, with each frame's last
//             beat, pushes one flag into the owed-frame queue: 1 when op_spa will write no
//             output frame for it (a frame of one beat, or g = 0 in the descriptor's
//             second beat), 0 otherwise. No beat passes while the queue has no room
//             (in_ready then depends on no input port: the kernel's FIFO ports are timed).
// Golden:     model/attn_k.py::gtap_flags
// Latency:    0 (combinational): a beat passes in the cycle it is offered; the flag is
//             pushed in the cycle of the last beat's handshake; in_ready is op_spa's
//             in_ready and the queue's room, never an input port's value
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_last;
//             u [stream]: u_valid, u_ready, u_data, u_last;
//             push [pulse]: f_push, f_empty;
//             room [level]: f_room
// Parameters: AK_G_BYTE, BEAT_W (MP_BEAT_W), BEAT_BYTES (MP_BEAT_BYTES)
`include "mp_params.svh"
`include "params.svh"

module ak_gtap (
    input logic clk,
    input logic rst_n,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    output logic                  u_valid,
    input  logic                  u_ready,
    output logic [`MP_BEAT_W-1:0] u_data,
    output logic                  u_last,

    output logic f_push,
    output logic f_empty,
    input  logic f_room
);

  localparam int unsigned BYTE_W = 8;  // one descriptor byte
  localparam int unsigned G_LSB = (`AK_G_BYTE - `MP_BEAT_BYTES) * BYTE_W;  // g in beat 1

  typedef enum logic [1:0] {
    B0,    // the frame's first beat is next
    B1,    // its second beat (the one holding g) is next
    BREST  // a later beat is next
  } pos_e;

  pos_e pos_q, pos_d;
  logic gz_q;  // the frame's g is 0 (seen in its second beat)
  logic gz_now, room, take, load_gz, empty;

  assign gz_now = (in_data[G_LSB+:BYTE_W] == '0);
  // every beat waits for a free entry, not only a last beat: in_ready must not depend on
  // in_last (a port-to-port path; synthesis 504eb5 failed on it with timed ports)
  assign room = f_room;
  assign u_valid = in_valid && room;
  assign in_ready = u_ready && room;
  assign u_data = in_data;
  assign u_last = in_last;
  assign take = in_valid && in_ready;
  assign load_gz = take && (pos_q == B1);
  assign f_push = take && in_last;
  assign f_empty = empty;

  always_comb begin
    pos_d = pos_q;
    empty = 1'b1;
    unique case (pos_q)
      B0: begin
        empty = 1'b1;  // a frame of one beat: its descriptor reads as g = 0
        pos_d = in_last ? B0 : B1;
      end
      B1: begin
        empty = gz_now;
        pos_d = in_last ? B0 : BREST;
      end
      BREST: begin
        empty = gz_q;
        pos_d = in_last ? B0 : BREST;
      end
      default: begin
        empty = 1'b1;
        pos_d = B0;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) pos_q <= B0;
    else if (take) pos_q <= pos_d;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) gz_q <= 1'b0;
    else if (load_gz) gz_q <= gz_now;
  end

endmodule
