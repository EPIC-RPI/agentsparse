// Module:     mp_consumer
// Function:   The harness's consumer of the unit's output stream, in one of three modes:
//             sink (always ready), drain (ready while the drain buffer has room; beats go
//             to the drain writer), throttled (ready = bit 0 of a pattern register that
//             is loaded at start and rotates right every job cycle).
// Golden:     model/consumer.py::ready_pattern
// Latency:    combinational (ready and the drain push follow the inputs in the same cycle)
// Interfaces: config [static]: mode, pattern (stable from start to done);
//             start [pulse]: start (load the pattern);
//             run [level]: run (job cycles);
//             in [stream]: in_valid, in_ready, in_data, in_last (from the unit);
//             drain [stream]: drain_valid, drain_ready, drain_data, drain_last (to the drain
//               writer);
//             accept [pulse]: accept (a beat transferred this cycle)
// Parameters: OUT_W, PATTERN_W
`include "mp_params.svh"

module mp_consumer (
    input logic clk,
    input logic rst_n,

    input logic [              1:0] mode,
    input logic [`MP_PATTERN_W-1:0] pattern,
    input logic                     start,
    input logic                     run,

    input  logic                 in_valid,
    output logic                 in_ready,
    input  logic [`MP_OUT_W-1:0] in_data,
    input  logic                 in_last,

    output logic                 drain_valid,
    input  logic                 drain_ready,
    output logic [`MP_OUT_W-1:0] drain_data,
    output logic                 drain_last,

    output logic accept
);

  localparam logic [1:0] MODE_DRAIN = 1;  // model/config.py CONSUMER_MODES: drain
  localparam logic [1:0] MODE_THROTTLED = 2;  // model/config.py CONSUMER_MODES: throttled

  logic [`MP_PATTERN_W-1:0] pat_q, pat_d;

  always_comb begin
    pat_d = pat_q;
    if (start) pat_d = pattern;
    else if (run) pat_d = {pat_q[0], pat_q[`MP_PATTERN_W-1:1]};
  end

  always_ff @(posedge clk) begin
    if (!rst_n) pat_q <= '0;
    else pat_q <= pat_d;
  end

  always_comb begin
    unique case (mode)
      MODE_DRAIN:     in_ready = drain_ready;
      MODE_THROTTLED: in_ready = pat_q[0];
      default:        in_ready = 1'b1;  // sink
    endcase
  end

  assign drain_valid = in_valid && (mode == MODE_DRAIN);
  assign drain_data  = in_data;
  assign drain_last  = in_last;
  assign accept      = in_valid && in_ready;

endmodule : mp_consumer
