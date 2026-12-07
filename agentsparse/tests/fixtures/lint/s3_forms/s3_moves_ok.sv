// Module:     s3_moves_ok
// Function:   Lint fixture: S3 (v1.3) named values, bit-moves registered under one enable:
//             a shift register, a delay line, a half swap, a constant shift with a
//             size cast, a replication, a struct literal, a constant-slice target,
//             a concatenation target.
// Golden:     model/demo.py::s3_moves_ok
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_moves_ok #(
    parameter int W = 8,  // data width
    parameter int N = 4   // delay-line depth
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         en,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  typedef struct packed {
    logic [W/2-1:0] hi;  // upper half
    logic [W/2-1:0] lo;  // lower half
  } pair_t;
  logic [W-1:0] sh_q, sw_q, sx_q, rp_q, lo_q;
  logic [W/2-1:0] hi_q, lw_q;
  logic  [W-1:0] dl_q[N];
  pair_t         p_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sh_q <= '0;
    end else if (en) begin
      sh_q <= {sh_q[W-2:0], a[0]};
      sw_q <= {a[W/2-1:0], a[W-1:W/2]};
      sx_q <= W'(a >> 2);
      rp_q <= {(W / 2) {a[1:0]}};
      p_q <= '{hi: a[W/2-1:0], lo: a[W-1:W/2]};
      lo_q[W/2-1:0] <= a[W-1:W/2];
      lo_q[W-1:W/2] <= a[W/2-1:0];
      {hi_q, lw_q} <= {a[W/2-1:0], a[W-1:W/2]};
      dl_q[0] <= a;
      for (int i = 1; i < N; i++) dl_q[i] <= dl_q[i-1];
    end
  end

  assign y = sh_q ^ sw_q ^ sx_q ^ rp_q ^ p_q ^ lo_q ^ {hi_q, lw_q} ^ dl_q[N-1];
endmodule
