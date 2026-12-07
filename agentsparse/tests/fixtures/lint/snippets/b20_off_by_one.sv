// Module:     b20_off_by_one
// Function:   Emits LEN beats after start.
// Golden:     model/snip.py::b20_off_by_one
// Latency:    1 cycle
// Interfaces: start [level]: start; out [stream]: out_valid, out_ready, out_last
// Parameters: LEN, CW

module b20_off_by_one #(
    parameter int LEN = 8,  // beats per burst
    parameter int CW  = 4   // counter width
) (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    output logic out_valid,
    input  logic out_ready,
    output logic out_last
);

  logic [CW-1:0] cnt_d, cnt_q;  // beats sent
  logic busy_d, busy_q;  // burst in progress

  always_comb begin
    cnt_d = cnt_q;
    busy_d = busy_q;
    out_last = busy_q && cnt_q == CW'(LEN);
    if (start && !busy_q) begin
      busy_d = 1'b1;
      cnt_d  = '0;
    end else if (busy_q && out_ready) begin
      cnt_d = cnt_q + 1'b1;
      if (out_last) busy_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cnt_q  <= '0;
      busy_q <= 1'b0;
    end else begin
      cnt_q  <= cnt_d;
      busy_q <= busy_d;
    end
  end

  assign out_valid = busy_q;

endmodule
