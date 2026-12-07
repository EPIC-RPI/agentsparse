// Test fixture: the library asp_width beside its pre-rewrite reference on the same inputs;
// tests/test_lib_rtl.py compares every output in every cycle.
module width_equiv #(
    parameter int unsigned IN_W  = 256,  // input word bits
    parameter int unsigned OUT_W = 512   // output word bits
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             in_valid,
    input  logic [ IN_W-1:0] in_data,
    input  logic             in_last,
    input  logic             out_ready,
    output logic             new_in_ready,
    output logic             new_out_valid,
    output logic [OUT_W-1:0] new_out_data,
    output logic             new_out_last,
    output logic             ref_in_ready,
    output logic             ref_out_valid,
    output logic [OUT_W-1:0] ref_out_data,
    output logic             ref_out_last
);
  asp_width #(.IN_W(IN_W), .OUT_W(OUT_W)) u_new (
      .clk, .rst_n, .in_valid, .in_ready(new_in_ready), .in_data, .in_last,
      .out_valid(new_out_valid), .out_ready, .out_data(new_out_data), .out_last(new_out_last));
  asp_width_ref #(.IN_W(IN_W), .OUT_W(OUT_W)) u_ref (
      .clk, .rst_n, .in_valid, .in_ready(ref_in_ready), .in_data, .in_last,
      .out_valid(ref_out_valid), .out_ready, .out_data(ref_out_data), .out_last(ref_out_last));
endmodule
