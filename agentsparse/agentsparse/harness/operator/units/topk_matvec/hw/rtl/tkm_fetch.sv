// Module:     tkm_fetch
// Function:   Reads and accumulates the selected columns, then streams the results:
//             tkm_issue requests each column and parks its activation in the column FIFO
//             (the credit for columns in flight), tkm_mac adds the returning beats into
//             the accumulator RAM, and tkm_drain streams the RAM out once `draining`.
// Golden:     model/tkm.py::fetch_frame
// Latency:    first request 2 cycles after a selection is offered; a column's sum is in
//             the RAM 3 cycles after its last beat; first output beat 2 cycles after
//             drain_go (see the submodules)
// Interfaces: go (pulse: a frame starts); base (weights, stable); sel_valid/sel_ready/
//             sel_idx/sel_x (selections in); req_* (requests out); rsp_valid/rsp_ready/
//             rsp_data/rsp_tag/rsp_last (beats in, one tag, request order); col_end
//             (pulse per column accumulated); mac_idle; draining (level: the drain owns
//             the RAM read port), drain_go (pulse); out_valid/out_ready/out_data/out_last
//             (output stream); drain_done (pulse)
// Parameters: N_OUT, W_W, ACT_W, ACC_W, IDX_W, COL_DEPTH, BEAT_W, OUT_W, ADDR_W,
//             BEATS_W, TAG_W
`include "params.svh"
`include "mp_params.svh"

module tkm_fetch (
    input logic clk,
    input logic rst_n,

    input logic                  go,
    input logic [`MP_ADDR_W-1:0] base,

    input  logic                     sel_valid,
    output logic                     sel_ready,
    input  logic        [`IDX_W-1:0] sel_idx,
    input  logic signed [`ACT_W-1:0] sel_x,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,
    input  logic [ `MP_TAG_W-1:0] rsp_tag,
    input  logic                  rsp_last,

    output logic col_end,
    output logic mac_idle,
    input  logic draining,
    input  logic drain_go,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,
    output logic                 drain_done
);

  localparam int unsigned LANES = `MP_BEAT_W / `W_W;  // weights per beat
  localparam int unsigned AW = $clog2(`N_OUT * `W_W / `MP_BEAT_W);  // log2 beats/column
  localparam int unsigned WORD_W = LANES * `ACC_W;  // accumulator RAM word bits

  logic col_valid, col_ready, cq_valid, cq_ready, wr_en;
  logic signed [`ACT_W-1:0] col_x, cq_x;
  logic [$clog2(`COL_DEPTH+1)-1:0] cq_count;
  logic [AW-1:0] mac_rd_addr, drain_rd_addr, wr_addr;
  logic [WORD_W-1:0] rd_data, wr_data;

  tkm_issue u_issue (
      .clk,
      .rst_n,
      .base,
      .sel_valid,
      .sel_ready,
      .sel_idx,
      .sel_x,
      .col_valid,
      .col_ready,
      .col_x,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag
  );

  asp_fifo #(
      .WIDTH(`ACT_W),
      .DEPTH(`COL_DEPTH)
  ) u_cols (
      .clk,
      .rst_n,
      .push_valid(col_valid),
      .push_ready(col_ready),
      .push_data (col_x),
      .pop_valid (cq_valid),
      .pop_ready (cq_ready),
      .pop_data  (cq_x),
      .count     (cq_count)
  );

  tkm_mac #(
      .LANES(LANES),
      .AW(AW)
  ) u_mac (
      .clk,
      .rst_n,
      .go,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .col_valid(cq_valid),
      .col_ready(cq_ready),
      .col_x(cq_x),
      .rd_addr(mac_rd_addr),
      .rd_data,
      .wr_en,
      .wr_addr,
      .wr_data,
      .col_end,
      .idle(mac_idle)
  );

  asp_ram_sdp #(
      .AW(AW),
      .DW(WORD_W)
  ) u_acc (
      .clk,
      .wr_en,
      .wr_addr,
      .wr_data,
      .rd_addr(draining ? drain_rd_addr : mac_rd_addr),
      .rd_data
  );

  tkm_drain #(
      .LANES(LANES),
      .AW(AW)
  ) u_drain (
      .clk,
      .rst_n,
      .go(drain_go),
      .rd_addr(drain_rd_addr),
      .rd_data,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .done(drain_done)
  );

  // One tag, so rsp_tag is always 0; rsp_last is implied by the beat count.
  logic unused;
  assign unused = &{1'b0, rsp_tag, rsp_last, cq_count};

endmodule : tkm_fetch
