// Module:     st_wrap
// Function:   The stream wrapper around a unit: watches the unit's input and output
//             streams (it never drives them) and keeps the job state, the counters and the
//             output checksum.
// Golden:     none (structural)
// Latency:    as st_counters and st_checksum: 1 cycle from an event to its count
// Interfaces: start [pulse]: start (begin a job);
//             run [level]: run (job in progress);
//             done [pulse]: done;
//             unit in [stream]: in_valid, in_ready (the unit's input handshake, observed);
//             unit out [stream]: out_valid, out_ready, out_data, out_last (the unit's output
//               stream, observed);
//             results [level]: counters, checksum
// Parameters: OUT_W, CNT_W, N_COUNTERS, CSUM_W
`include "st_params.svh"

module st_wrap (
    input logic clk,
    input logic rst_n,

    input  logic start,
    output logic run,
    output logic done,

    input logic                 in_valid,
    input logic                 in_ready,
    input logic                 out_valid,
    input logic                 out_ready,
    input logic [`ST_OUT_W-1:0] out_data,
    input logic                 out_last,

    output logic [`ST_CNT_W*`ST_N_COUNTERS-1:0] counters,
    output logic [              `ST_CSUM_W-1:0] checksum
);

  st_counters u_counters (
      .clk,
      .rst_n,
      .start,
      .in_fire  (in_valid && in_ready),
      .in_stall (in_valid && !in_ready),
      .out_fire (out_valid && out_ready),
      .out_stall(out_valid && !out_ready),
      .out_last,
      .run,
      .done,
      .counters
  );

  st_checksum u_checksum (
      .clk,
      .rst_n,
      .clear     (start),
      .beat_valid(out_valid && out_ready && run),
      .beat_data (out_data),
      .checksum
  );

endmodule : st_wrap
