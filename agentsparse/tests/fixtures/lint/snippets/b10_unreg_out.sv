// Module:     b10_unreg_out
// Function:   Registered stream stage adding one; counts beats.
// Golden:     model/snip.py::b10_unreg_out
// Latency:    1 cycle (output registered)
// Interfaces: in [stream]: in_valid, in_ready, in_data; out [stream]: out_valid, out_ready, out_data; beats [level]: beats
// Parameters: W

module b10_unreg_out #(
    parameter int W = 8  // width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data,
    output logic [W-1:0] beats
);

  logic [W-1:0] beats_d, beats_q;  // transfers so far

  assign in_ready  = out_ready;
  assign out_valid = in_valid;
  assign out_data  = in_data + 1'b1;
  assign beats_d   = beats_q + W'(out_valid && out_ready);

  always_ff @(posedge clk) begin
    if (!rst_n) beats_q <= '0;
    else beats_q <= beats_d;
  end

  assign beats = beats_q;

endmodule
