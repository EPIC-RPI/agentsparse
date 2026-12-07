// Module:     kept_counter
// Function:   Counts the transfers of a stream whose keep flag is set, wrapping at
//             2^COUNT_W; clear restarts the count at zero.
// Golden:     model/sparsify.py::count_kept
// Latency:    1 cycle (count includes a transfer from the cycle after it)
// Interfaces: in_valid, in_ready (the observed stream: a transfer is both high);
//             in_keep (keep flag of the element transferred); clear (synchronous
//             restart); count (output, registered)
// Parameters: COUNT_W

`include "params.svh"

module kept_counter (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                clear,
    input  logic                in_valid,
    input  logic                in_ready,
    input  logic                in_keep,
    output logic [`COUNT_W-1:0] count
);

  logic [`COUNT_W-1:0] count_q, count_d;

  always_comb begin
    count_d = count_q;
    if (clear) count_d = '0;
    else if (in_valid && in_ready && in_keep) count_d = count_q + 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) count_q <= '0;
    else count_q <= count_d;
  end

  assign count = count_q;

endmodule
