// Module:     tst_inc
// Function:   Adds one to every word of a stream of frames; last passes through.
// Golden:     none (structural)
// Latency:    1 cycle (a register stage)
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_last; out [stream]: out_valid, out_ready, out_data, out_last
// Parameters: none

module tst_inc (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic [31:0] in_data,
    input  logic        in_last,
    output logic        out_valid,
    input  logic        out_ready,
    output logic [31:0] out_data,
    output logic        out_last
);
  logic        v_q;
  logic [31:0] d_q;
  logic        l_q;

  assign in_ready  = !v_q || out_ready;
  assign out_valid = v_q;
  assign out_data  = d_q;
  assign out_last  = l_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v_q <= 1'b0;
    end else if (in_ready) begin
      v_q <= in_valid;
    end
  end

  always_ff @(posedge clk) begin
    if (in_valid && in_ready) begin
      d_q <= in_data + 32'd1;
      l_q <= in_last;
    end
  end
endmodule
