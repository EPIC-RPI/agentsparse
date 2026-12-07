// Module:     b21_x_hidden
// Function:   Flag table; returns whether the entry at idx is set.
// Golden:     model/snip.py::b21_x_hidden
// Latency:    1 cycle
// Interfaces: wr [level]: wr, widx; rd [level]: idx; y [level]: y
// Parameters: N, AW

module b21_x_hidden #(
    parameter int N  = 4,  // entries
    parameter int AW = 2   // index width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          wr,
    input  logic [AW-1:0] widx,
    input  logic [AW-1:0] idx,
    output logic          y
);

  logic [N-1:0] flag_d, flag_q;  // flags, never reset
  logic y_d, y_q;  // output register

  always_comb begin
    flag_d = flag_q;
    if (wr) flag_d[widx] = 1'b1;
    if (flag_q[idx]) y_d = 1'b1;
    else y_d = 1'b0;
  end

  always_ff @(posedge clk) begin
    flag_q <= flag_d;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) y_q <= 1'b0;
    else y_q <= y_d;
  end

  assign y = y_q;

endmodule
