// A one-entry output register with a back-pressure bug: on the third stall cycle in a row
// the held word is overwritten by the input. asp_stream_out_chk's FAIR = 2 assumption
// (the sink waits at most two cycles) hides it; a proof without that assumption finds it.
module late_stall (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [3:0] in_data,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [3:0] out_data
);

  logic       full_q;
  logic [3:0] data_q;
  logic [1:0] stall_q;  // stall cycles in a row, saturating

  assign in_ready  = !full_q || out_ready;
  assign out_valid = full_q;
  assign out_data  = data_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      full_q  <= 1'b0;
      stall_q <= '0;
      data_q  <= '0;
    end else begin
      if (in_valid && in_ready) begin
        full_q <= 1'b1;
        data_q <= in_data;
      end else if (out_ready) begin
        full_q <= 1'b0;
      end
      stall_q <= (full_q && !out_ready) ? (stall_q == 2'd3 ? stall_q : stall_q + 2'd1) : 2'd0;
      if (stall_q == 2'd2 && full_q && !out_ready) data_q <= in_data;  // the bug
    end
  end

endmodule
