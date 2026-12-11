// Module:     ak_fill
// Function:   Writes one output frame per owed-frame flag, in order: for a flag of 0
//             op_spa's next output frame, beat for beat to its last; for a flag of 1
//             (op_spa writes nothing for that frame) one zero beat with last. The flag is
//             popped with the frame's last beat. Holds op_spa's done until no frame is
//             owed, so a call never ends before its last filler beat has left; done is
//             registered (no path from an input port to it).
//             AK_FILL = 0 (the negative control nc-no-fill only) drops flagged frames.
// Golden:     model/attn_k.py::fill_stream
// Latency:    0 (combinational) for the beats: a beat of op_spa leaves in the cycle it is
//             offered, a filler beat is offered while its flag heads the queue; done 1
//             cycle after op_spa's done, or the cycle after the last owed frame left
// Interfaces: flag [level]: f_have, f_empty;
//             pop [pulse]: f_pop;
//             u [stream]: u_valid, u_ready, u_data, u_last;
//             out [stream]: out_valid, out_ready, out_data, out_last;
//             call [pulse]: u_done, done
// Parameters: AK_FILL, OUT_W (MP_OUT_W)
`include "mp_params.svh"
`include "params.svh"

module ak_fill (
    input logic clk,
    input logic rst_n,

    input  logic f_have,
    input  logic f_empty,
    output logic f_pop,

    input  logic                 u_valid,
    output logic                 u_ready,
    input  logic [`MP_OUT_W-1:0] u_data,
    input  logic                 u_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,

    input  logic u_done,
    output logic done
);

  localparam logic FILL_ON = (`AK_FILL != 0);  // 0: the negative control nc-no-fill

  logic fill, drop, pass, pend_d, pend_q;

  assign fill = f_have && f_empty && FILL_ON;  // a filler beat is owed
  assign drop = f_have && f_empty && !FILL_ON;  // nc-no-fill: the flag goes, no beat
  assign pass = f_have && !f_empty;  // op_spa's frame is owed
  assign out_valid = fill || (pass && u_valid);
  assign out_data = fill ? '0 : u_data;
  assign out_last = fill || u_last;
  assign u_ready = pass && out_ready;
  assign f_pop = drop || (out_valid && out_ready && out_last);

  // the call's end: op_spa's done, registered, then held while a frame is still owed (a
  // flag pushed in the cycle of op_spa's done is in the queue one cycle later)
  assign pend_d = u_done || (pend_q && f_have);
  assign done = pend_q && !f_have;

  always_ff @(posedge clk) begin
    if (!rst_n) pend_q <= 1'b0;
    else pend_q <= pend_d;
  end

endmodule
