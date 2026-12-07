// Module:     op_checksum
// Function:   The output checksum of a call: each output beat the drain accepted is
//             registered once, then folded and summed by the memory-path checksum
//             (mp_checksum); idle while neither holds a beat.
// Golden:     model/shell.py::checksum
// Latency:    3 cycles from an accepted beat to the updated checksum (register, fold, sums)
// Interfaces: clear (pulse at call start); beat_valid, beat_data (a beat the drain took,
//             no handshake); checksum, idle
// Parameters: OUT_W, CSUM_W
`include "mp_params.svh"

module op_checksum (
    input logic clk,
    input logic rst_n,

    input logic                 clear,
    input logic                 beat_valid,
    input logic [`MP_OUT_W-1:0] beat_data,

    output logic [`MP_CSUM_W-1:0] checksum,
    output logic                  idle
);

  // The register keeps a unit's output (a RAM read in the reference unit) and the unit
  // select's multiplexer out of the fold's XOR tree: those were one path, the slowest.
  logic v_q, v_d;
  logic [`MP_OUT_W-1:0] data_q, data_d;
  logic sums_idle;

  assign v_d    = beat_valid && !clear;
  assign data_d = beat_data;

  always_ff @(posedge clk) begin
    if (!rst_n) v_q <= 1'b0;
    else v_q <= v_d;
  end

  always_ff @(posedge clk) begin  // data register: valid only with v_q
    data_q <= data_d;
  end

  mp_checksum u_sums (
      .clk,
      .rst_n,
      .clear,
      .beat_valid(v_q),
      .beat_data (data_q),
      .checksum,
      .idle      (sums_idle)
  );

  assign idle = sums_idle && !v_q;

endmodule : op_checksum
