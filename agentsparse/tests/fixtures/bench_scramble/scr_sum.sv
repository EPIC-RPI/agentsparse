// A registered input stage and a running sum, presented on a last beat. BUG=1 plants the
// reset-value fault a mutation run found in asp_mac_lanes: the stage's valid resets
// to 1, so the inputs held during reset become a beat (invisible while they are zero).
// BUG=2 adds a payload nobody offered: the sum also takes the input while valid is low
// when the payload's top bit is set (invisible while a gap holds the last item's payload).
// BUG=3 drops the sum's reset, leaving its clear input to zero it (a clear driven at
// random in reset would do the reset's work and hide the fault: clear is no payload).
module scr_sum #(
    parameter int unsigned BUG = 0
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        clear,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic [ 7:0] in_data,
    input  logic        in_last,
    output logic        out_valid,
    input  logic        out_ready,
    output logic [15:0] out_data
);
  logic v_q, last_q;
  logic [7:0] d_q;
  logic [15:0] sum_q;
  logic out_v_q;
  assign in_ready = !out_v_q;
  always_ff @(posedge clk) begin
    if (!rst_n) v_q <= (BUG == 1);
    else if (in_ready) v_q <= in_valid || (BUG == 2 && in_data[7] && in_data[0]);
  end
  always_ff @(posedge clk) begin
    if (in_ready) d_q <= in_data;
    if (in_ready) last_q <= in_last;
  end
  always_ff @(posedge clk) begin
    if (!rst_n && BUG != 3) sum_q <= '0;
    else if (clear) sum_q <= '0;
    else if (v_q && in_ready) sum_q <= (out_v_q ? '0 : sum_q) + 16'(d_q);
    else if (out_v_q && out_ready) sum_q <= '0;
  end
  always_ff @(posedge clk) begin
    if (!rst_n) out_v_q <= 1'b0;
    else if (out_v_q && out_ready) out_v_q <= 1'b0;
    else if (v_q && last_q) out_v_q <= 1'b1;
  end
  assign out_valid = out_v_q;
  assign out_data  = sum_q;
endmodule
