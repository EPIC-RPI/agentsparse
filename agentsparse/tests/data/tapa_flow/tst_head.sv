// Module:     tst_head
// Function:   Passes the first word of each input frame as a one-word output frame (last
//             set) and drops the rest of the input frame: its output frame ends before its
//             input frame's last.
// Golden:     none (structural)
// Latency:    1 cycle (a register stage)
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_last; out [stream]: out_valid, out_ready, out_data, out_last
// Parameters: none

module tst_head (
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
  logic        mid_q;  // inside an input frame, past its first word

  assign in_ready  = !v_q || out_ready;
  assign out_valid = v_q;
  assign out_data  = d_q;
  assign out_last  = 1'b1;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v_q   <= 1'b0;
      mid_q <= 1'b0;
    end else begin
      if (out_valid && out_ready) v_q <= 1'b0;
      if (in_valid && in_ready) begin
        if (!mid_q) v_q <= 1'b1;
        mid_q <= !in_last;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (in_valid && in_ready && !mid_q) d_q <= in_data;
  end
endmodule
