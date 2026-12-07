// Module:     tkm_mac
// Function:   Accumulates the weight beats of the selected columns: beat b of a column
//             holds rows LANES*b .. LANES*b + LANES-1, so it adds x * w for those LANES
//             rows into accumulator word b (read, add, write back). The column's
//             activation x is the head of the column FIFO, popped with the column's last
//             beat. The first column of a frame writes x * w instead of adding (clear).
// Golden:     model/tkm.py::mac_columns
// Latency:    4 stages: beat registered (t+1, word read issued), products registered
//             (t+2, word arrives), word and products registered again (t+3), sum written
//             at the end of t+3; a word read again is at least COL_BEATS >= 4 beats
//             later, so it always sees its last write
// Interfaces: go (pulse, before the frame's first beat); rsp_valid/rsp_ready/rsp_data
//             (weight beats in, request order; rsp_ready = a column activation is there);
//             col_valid/col_ready/col_x (column activations in, from a FIFO);
//             accumulator RAM: rd_addr -> rd_data (one cycle), wr_en/wr_addr/wr_data;
//             col_end (pulse: a column's last beat accepted); idle (no beat in flight)
// Parameters: N_OUT, W_W, ACT_W, ACC_W, BEAT_W
`include "params.svh"
`include "mp_params.svh"

module tkm_mac #(
    parameter int unsigned LANES = `MP_BEAT_W / `W_W,  // weights (rows) per beat
    parameter int unsigned AW = $clog2(`N_OUT * `W_W / `MP_BEAT_W)  // log2 beats/column
) (
    input logic clk,
    input logic rst_n,

    input logic go,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,

    input  logic                     col_valid,
    output logic                     col_ready,
    input  logic signed [`ACT_W-1:0] col_x,

    output logic [AW-1:0] rd_addr,
    input logic [LANES*`ACC_W-1:0] rd_data,
    output logic wr_en,
    output logic [AW-1:0] wr_addr,
    output logic [LANES*`ACC_W-1:0] wr_data,

    output logic col_end,
    output logic idle
);

  localparam int unsigned PROD_W = `ACT_W + `W_W;  // bits of one signed product

  logic [AW-1:0] beat_q, beat_d;  // beat number of the next response in its column
  logic first_q, first_d;  // the next response belongs to the frame's first column
  logic fire;
  // stage 0: the beat as accepted
  logic v0_q, f0_q;
  logic [AW-1:0] a0_q;
  logic signed [`ACT_W-1:0] x0_q;
  logic [`MP_BEAT_W-1:0] d0_q;
  // stage 1: its products (the accumulator word is on rd_data)
  logic v1_q, f1_q;
  logic [AW-1:0] a1_q;
  logic signed [LANES-1:0][PROD_W-1:0] p1_q, p1_d;
  // stage 2: products and word registered (the RAM's own output register), then added
  logic v2_q, f2_q;
  logic [AW-1:0] a2_q;
  logic signed [LANES-1:0][PROD_W-1:0] p2_q;
  logic [LANES*`ACC_W-1:0] r2_q;

  assign rsp_ready = col_valid;
  assign fire = rsp_valid && rsp_ready;
  assign col_end = fire && (beat_q == {AW{1'b1}});
  assign col_ready = col_end;  // pop the activation with its column's last beat
  assign idle = !v0_q && !v1_q && !v2_q;
  assign rd_addr = a0_q;  // the word arrives with stage 1

  always_comb begin
    beat_d  = fire ? beat_q + 1'b1 : beat_q;
    first_d = col_end ? 1'b0 : first_q;
    if (go) begin
      beat_d  = '0;
      first_d = 1'b1;
    end
    for (int unsigned l = 0; l < LANES; l++) begin
      p1_d[l] = PROD_W'(x0_q * $signed(d0_q[`W_W*l+:`W_W]));
    end
    // stage 2: add the products to the word (or replace it on the first column). Both
    // operands come from registers: the RAM's read is registered once more (r2_q),
    // which Vivado maps to the block RAM's output register, so no RAM-to-RAM path
    // runs through the adder.
    for (int unsigned l = 0; l < LANES; l++) begin
      wr_data[`ACC_W*l+:`ACC_W] = `ACC_W'($signed(p2_q[l])) + (f2_q ? '0 : r2_q[`ACC_W*l+:`ACC_W]);
    end
  end

  assign wr_en   = v2_q;
  assign wr_addr = a2_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      beat_q <= '0;
      first_q <= 1'b0;
      v0_q <= 1'b0;
      v1_q <= 1'b0;
      v2_q <= 1'b0;
    end else begin
      beat_q <= beat_d;
      first_q <= first_d;
      v0_q <= fire;
      v1_q <= v0_q;
      v2_q <= v1_q;
    end
  end

  always_ff @(posedge clk) begin  // datapath registers: no reset needed
    if (fire) begin
      a0_q <= beat_q;
      f0_q <= first_q;
      x0_q <= col_x;
      d0_q <= rsp_data;
    end
    a1_q <= a0_q;
    f1_q <= f0_q;
    p1_q <= p1_d;
    a2_q <= a1_q;
    f2_q <= f1_q;
    p2_q <= p1_q;
    r2_q <= rd_data;
  end

endmodule : tkm_mac
