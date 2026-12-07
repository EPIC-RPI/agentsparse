// Test fixture: module name and widths disagree with the sidecar.
module drift_cellx #(
    parameter  int W     = 8,
    localparam int OUT_W = W + 1
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);
  assign y = $signed(a) + $signed(b);
endmodule
