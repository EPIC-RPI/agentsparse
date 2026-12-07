// Test fixture: the vendored PULP `counter` with flat ports.
module tbw_counter #(
    parameter int unsigned WIDTH = 4,
    parameter bit STICKY = 1'b0
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             clear,
    input  logic             en,
    input  logic             load,
    input  logic             down,
    input  logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q,
    output logic             overflow
);
  counter #(
      .WIDTH(WIDTH),
      .STICKY_OVERFLOW(STICKY)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .clear_i(clear),
      .en_i(en),
      .load_i(load),
      .down_i(down),
      .d_i(d),
      .q_o(q),
      .overflow_o(overflow)
  );
endmodule
