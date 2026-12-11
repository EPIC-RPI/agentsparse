// Module:     l4_xgate
// Function:   The gate on the activation stream between d_quant and the lane groups: while
//             pass is high it hands the stream's words on (the decoder holds pass for
//             exactly one frame, a LOADX's); while stub is high it offers one stub word
//             instead (an S8 header with n = 0 and last: the vector a RUN with no LOADX
//             before it makes the groups load); otherwise nothing passes.
// Golden:     model/l4c.py::xgate
// Latency:    0 (combinational)
// Interfaces: control [level]: pass, stub (the decoder's state: never both);
//             x [stream]: x_valid, x_ready, x_data, x_last (S8 from d_quant);
//             xg [stream]: xg_valid, xg_ready, xg_data, xg_last (to the lane groups);
//             events [pulse]: w_take, f_end (a word of the passing frame taken; a frame
//               or the stub word handed on whole)
// Parameters: BEAT_W

`include "params.svh"

module l4_xgate #(
    parameter int unsigned BEAT_W = `BEAT_W  // activation word bits
) (
    input logic pass,
    input logic stub,

    input  logic              x_valid,
    output logic              x_ready,
    input  logic [BEAT_W-1:0] x_data,
    input  logic              x_last,

    output logic              xg_valid,
    input  logic              xg_ready,
    output logic [BEAT_W-1:0] xg_data,
    output logic              xg_last,

    output logic w_take,
    output logic f_end
);

  // an S8 stub (decode-kernel contract 3.2): the magic at [127:96], n = 0
  localparam logic [BEAT_W-1:0] STUB_X = BEAT_W'(128'h5851_0001_0000_0000_0000_0000_0000_0000);

  assign xg_valid = (pass && x_valid) || stub;
  assign x_ready  = pass && xg_ready;
  assign xg_data  = stub ? STUB_X : x_data;
  assign xg_last  = stub || x_last;
  assign w_take   = pass && x_valid && xg_ready;
  assign f_end    = xg_valid && xg_ready && xg_last;

endmodule : l4_xgate
