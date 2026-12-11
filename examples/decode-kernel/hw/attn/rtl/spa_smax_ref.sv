// Module:     spa_smax_ref
// Function:   The frame's reference m and the rescale decision, taken once per entry when
//             its first value token is taken (take): the frame's first entry sets m = mb; a
//             later entry with mb > m raises m to mb and asks for a rescale by up = mb - m
//             (resc, up saturated at 63); otherwise m stays and up = 0.
// Golden:     model/op_spa.py::ref_update
// Latency:    up and resc combinational from mb and m (read in the take cycle); m one cycle
//             after take
// Interfaces: ctrl [pulse]: start;
//             entry [pulse]: take, mb;
//             decision [level]: up, resc;
//             ref [level]: m
// Parameters: G_MAX, Y_W, FY
`include "params.svh"

module spa_smax_ref #(
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned Y_W = `Y_W,  // bits of a logit
    parameter int unsigned FY = `FY,  // fractional bits of a logit
    parameter int unsigned REF_W = Y_W - FY + 1,  // bits of a reference
    parameter int unsigned UP_W = 6  // bits of a rescale shift (63 at most)
) (
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic take,
    input logic [G_MAX*REF_W-1:0] mb,
    output logic [G_MAX*UP_W-1:0] up,
    output logic resc,
    output logic [G_MAX*REF_W-1:0] m
);

  localparam int unsigned UP_MAX = (1 << UP_W) - 1;  // 63

  logic m_set_q, m_set_d;  // m holds a reference of this frame
  logic [G_MAX*REF_W-1:0] m_q, m_d;
  logic [G_MAX-1:0] rise;  // per query: the entry's mb is above m

  for (genvar g = 0; g < G_MAX; g++) begin : gen_ref
    logic signed [REF_W-1:0] mb_g, m_g;
    logic [REF_W-1:0] diff;  // mb - m, positive when it rises
    assign mb_g = mb[g*REF_W+:REF_W];
    assign m_g = m_q[g*REF_W+:REF_W];
    assign diff = mb_g - m_g;
    assign rise[g] = m_set_q && mb_g > m_g;
    assign up[g*UP_W+:UP_W] = !rise[g] ? '0 : (diff > REF_W'(UP_MAX)) ? UP_W'(UP_MAX) : UP_W'(diff);
    assign m_d[g*REF_W+:REF_W] = (take && (!m_set_q || rise[g])) ? mb_g : m_g;
  end
  assign resc = |rise;
  assign m = m_q;
  assign m_set_d = !start && (m_set_q || take);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      m_set_q <= 1'b0;
      m_q     <= '0;
    end else begin
      m_set_q <= m_set_d;
      m_q     <= m_d;
    end
  end

endmodule : spa_smax_ref
