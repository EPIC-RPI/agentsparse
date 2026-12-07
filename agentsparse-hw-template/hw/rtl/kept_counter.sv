// Module:     kept_counter
// Function:   Counts the transfers of one stream whose keep flag is set, wrapping at
//             2^COUNT_W. It watches the stream and never drives it.
// Golden:     model/sparsify.py::kept_count
// Latency:    1 cycle: count includes a transfer from the cycle after it happens
// Interfaces: in [stream]: in_valid, in_ready, in_keep (observed only);
//             count [level]: count
// Parameters: COUNT_W

`include "params.svh"

module kept_counter #(
    parameter int COUNT_W = `COUNT_W  // counter bits
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    input  logic               in_ready,
    input  logic               in_keep,
    output logic [COUNT_W-1:0] count
);

  logic [COUNT_W-1:0] count_d, count_q;

  always_comb begin
    count_d = count_q;
    if (in_valid && in_ready && in_keep) count_d = count_q + 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) count_q <= '0;
    else count_q <= count_d;
  end

  assign count = count_q;

endmodule
