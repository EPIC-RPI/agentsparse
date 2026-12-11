// Module:     l4_delay
// Function:   A fixed delay line of D registered stages: a valid bit (reset) and a
//             W-bit payload (not reset) move one stage a cycle.
// Golden:     model/l4.py::delay
// Latency:    D cycles from in_valid to out_valid; one item per cycle, no back-pressure
// Interfaces: in [valid-only]: in_valid, in_data;
//             out [valid-only]: out_valid, out_data
// Parameters: SB_W, SB_DLY (the defaults: the lane group's instance)

`include "params.svh"

module l4_delay #(
    parameter int unsigned W = `SB_W,   // payload bits
    parameter int unsigned D = `SB_DLY  // stages, >= 1
) (
    input logic clk,
    input logic rst_n,

    input logic         in_valid,
    input logic [W-1:0] in_data,

    output logic         out_valid,
    output logic [W-1:0] out_data
);

  for (genvar k = 0; k < D; k++) begin : g_st
    logic v_in, v_q;  // stage k's valid: its input, its register
    logic [W-1:0] d_in, d_q;
    if (k == 0) begin : g_head
      assign v_in = in_valid;
      assign d_in = in_data;
    end else begin : g_next
      assign v_in = g_st[k-1].v_q;
      assign d_in = g_st[k-1].d_q;
    end
    always_ff @(posedge clk) begin
      if (!rst_n) v_q <= 1'b0;
      else v_q <= v_in;
    end
    always_ff @(posedge clk) begin
      d_q <= d_in;
    end
  end

  assign out_valid = g_st[D-1].v_q;
  assign out_data  = g_st[D-1].d_q;

  if (D < 1 || W < 1) begin : gen_check
    $error("l4_delay: D and W must be >= 1");
  end

endmodule : l4_delay
