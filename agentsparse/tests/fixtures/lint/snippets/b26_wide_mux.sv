// Module:     b26_wide_mux
// Function:   64-entry coefficient table, registered read.
// Golden:     model/snip.py::b26_wide_mux
// Latency:    1 cycle
// Interfaces: w [level]: we, waddr, wdata; r [level]: idx, coef
// Parameters: W, N, AW

module b26_wide_mux #(
    parameter int W  = 32,  // width
    parameter int N  = 64,  // entries
    parameter int AW = 6    // index width
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] idx,
    output logic [ W-1:0] coef
);

  logic [W-1:0] tab_d[N], tab_q[N];  // table, reset to zero
  logic [W-1:0] c_d, c_q;  // read register

  always_comb begin
    tab_d = tab_q;
    if (we) tab_d[waddr] = wdata;
    c_d = '0;
    for (int i = 0; i < N; i++) begin
      if (idx == AW'(i)) c_d = tab_q[i];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int i = 0; i < N; i++) tab_q[i] <= '0;
      c_q <= '0;
    end else begin
      tab_q <= tab_d;
      c_q   <= c_d;
    end
  end

  assign coef = c_q;

endmodule
