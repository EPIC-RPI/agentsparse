module spin (
    input  logic clk,
    input  logic rst_n,
    output logic done
);
  assign done = 1'b0;
  logic unused;
  assign unused = clk ^ rst_n;
endmodule
