// Stress fixture helper: a stand-in for the vendor LUT1 primitive (inst_array).
module LUT1 #(
    parameter bit [1:0] INIT = 2'b01
) (
    input  logic I0,
    output logic O
);
  assign O = INIT[I0];
endmodule
