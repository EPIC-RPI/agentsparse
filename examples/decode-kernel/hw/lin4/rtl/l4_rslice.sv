// Module:     l4_rslice
// Function:   A register slice on a framed stream: the word and its last bit are
//             registered, one word a cycle passes; in_ready is low in reset and in the
//             first cycle after it, so no word is taken while the unit resets.
// Golden:     model/l4.py::rslice
// Latency:    1 cycle from an input handshake to out_valid; one word per cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_last;
//             out [stream]: out_valid, out_ready, out_data, out_last
// Parameters: BEAT_W
//
// Why not the library's stream_register: its ready_o is high while it is held in reset
// (its valid register is 0), so a word offered in reset is taken and then lost, and it
// resets asynchronously from a bridged rst_ni. This slice is the same one-entry register
// with a synchronous reset and ready held low until reset has been released.

`include "params.svh"

module l4_rslice #(
    parameter int unsigned W = `BEAT_W  // word bits
) (
    input logic clk,
    input logic rst_n,

    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    input  logic         in_last,

    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data,
    output logic         out_last
);

  logic alive_q;  // reset has been released (one cycle after rst_n rises)
  logic valid_q, valid_d, take;
  logic [W-1:0] data_q;
  logic last_q;

  assign in_ready = alive_q && (!valid_q || out_ready);
  assign take     = in_valid && in_ready;
  assign valid_d  = take || (valid_q && !out_ready);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      alive_q <= 1'b0;
      valid_q <= 1'b0;
    end else begin
      alive_q <= 1'b1;
      valid_q <= valid_d;
    end
  end

  always_ff @(posedge clk) begin
    if (take) begin
      data_q <= in_data;
      last_q <= in_last;
    end
  end

  assign out_valid = valid_q;
  assign out_data  = data_q;
  assign out_last  = last_q;

endmodule : l4_rslice
