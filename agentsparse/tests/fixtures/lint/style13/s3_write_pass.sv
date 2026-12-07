// Module:     s3_write_pass
// Function:   Lint fixture, hardware-style v1.3 S3 (f): one assignment per register per
//             path. Branches of one chain are apart; different constant slices, fields
//             and lanes are different registers; a delay line's first word and its
//             loop over the others are apart.
// Golden:     model/demo.py::s3_write_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_write_pass #(
    parameter int unsigned W = 8,  // data width
    parameter int unsigned N = 4   // delay-line depth
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         clr,
    input  logic         inc,
    input  logic         en,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  typedef struct packed {
    logic [W/2-1:0] hi;  // upper half
    logic [W/2-1:0] lo;  // lower half
  } pair_t;
  logic [W-1:0] cnt_q, half_q;
  logic [W-1:0] dl_q[N];
  pair_t p_q;

  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else if (clr) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + W'(1);
    else cnt_q <= cnt_q;
  end

  always_ff @(posedge clk) begin
    if (en) begin
      half_q[W/2-1:0] <= a[W-1:W/2];
      half_q[W-1:W/2] <= a[W/2-1:0];
      p_q.hi <= a[W/2-1:0];
      p_q.lo <= a[W-1:W/2];
      dl_q[0] <= a;
      for (int i = 1; i < N; i++) dl_q[i] <= dl_q[i-1];
    end
  end

  assign y = cnt_q ^ half_q ^ p_q ^ dl_q[N-1];
endmodule
