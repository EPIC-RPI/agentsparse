// Module:     tkm_back
// Function:   The back half of the unit, one frame at a time: takes a hand-off (slot,
//             T, take) from the front, runs the selector pass over that slot into the
//             selection FIFO, and lets tkm_fetch request, accumulate and stream the
//             frame's columns. Once all n_cols columns are accumulated and the MAC
//             pipeline is empty, the results are drained and the next hand-off is taken.
// Golden:     model/tkm.py::back_frame
// Golden-timing: model/tkm.py::back_cycles
// Latency:    output beats start 5 cycles after the last column's last beat; the next
//             hand-off is taken the cycle after the frame's out_last
// Interfaces: hf_valid/hf_ready/hf_slot/hf_thr/hf_take (hand-off in); n_cols, dense,
//             base (stable during a call); activation buffer read port rd_addr ->
//             rd_data; req_* / rsp_* (memory); out_* (output stream); frame_done (pulse)
// Parameters: CNT_W, MAG_W, IDX_W, ACT_W, IN_W, ACT_AW, SEL_DEPTH, ADDR_W, BEAT_W,
//             BEATS_W, TAG_W, OUT_W
`include "params.svh"
`include "mp_params.svh"

module tkm_back (
    input logic clk,
    input logic rst_n,

    input  logic              hf_valid,
    output logic              hf_ready,
    input  logic              hf_slot,
    input  logic [`MAG_W-1:0] hf_thr,
    input  logic [`CNT_W-1:0] hf_take,

    input logic [    `CNT_W-1:0] n_cols,
    input logic                  dense,
    input logic [`MP_ADDR_W-1:0] base,

    output logic [`ACT_AW-1:0] rd_addr,
    input  logic [  `IN_W-1:0] rd_data,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,
    input  logic                   rsp_valid,
    output logic                   rsp_ready,
    input  logic [ `MP_BEAT_W-1:0] rsp_data,
    input  logic [  `MP_TAG_W-1:0] rsp_tag,
    input  logic                   rsp_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,
    output logic                 frame_done
);

  typedef enum logic [1:0] {
    S_IDLE,   // waiting for a hand-off
    S_RUN,    // selector pass and column fetches
    S_FLUSH,  // the last column's sums are still in the MAC pipeline
    S_DRAIN   // results streaming out
  } state_e;

  state_e state_q, state_d;
  logic [`CNT_W-1:0] cols_q, cols_d;  // columns accumulated in this frame
  logic slot_q, slot_d;
  logic [`MAG_W-1:0] thr_q, thr_d;
  logic [`CNT_W-1:0] take_q, take_d;
  logic go, col_end, mac_idle, drain_go, drain_done, pass_done, cols_done;
  logic s_valid, s_ready, q_valid, q_ready;
  logic [`IDX_W-1:0] s_idx, q_idx;
  logic signed [`ACT_W-1:0] s_x, q_x;
  logic [$clog2(`SEL_DEPTH+1)-1:0] q_count;

  assign hf_ready = (state_q == S_IDLE);
  assign go = hf_valid && hf_ready;
  // The frame's last column is in: the pass may still be walking elements past the last
  // kept one; stop it, so it cannot run on into the next call under a new mode.
  assign cols_done = (state_q == S_RUN) && col_end && (cols_q == n_cols - 1'b1);
  assign drain_go = (state_q == S_FLUSH) && mac_idle;
  assign frame_done = drain_done;

  always_comb begin
    state_d = state_q;
    cols_d = col_end ? cols_q + 1'b1 : cols_q;
    {slot_d, thr_d, take_d} = {slot_q, thr_q, take_q};
    case (state_q)
      S_IDLE:
      if (go) begin
        state_d = S_RUN;
        cols_d = '0;
        {slot_d, thr_d, take_d} = {hf_slot, hf_thr, hf_take};
      end
      S_RUN:   if (cols_done) state_d = S_FLUSH;
      S_FLUSH: if (mac_idle) state_d = S_DRAIN;
      S_DRAIN: if (drain_done) state_d = S_IDLE;
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      cols_q  <= '0;
      slot_q  <= 1'b0;
      thr_q   <= '0;
      take_q  <= '0;
    end else begin
      state_q <= state_d;
      cols_q  <= cols_d;
      slot_q  <= slot_d;
      thr_q   <= thr_d;
      take_q  <= take_d;
    end
  end

  tkm_select u_select (
      .clk,
      .rst_n,
      .go,
      .stop(cols_done),
      .slot(slot_q),
      .thr(thr_q),
      .take(take_q),
      .dense,
      .rd_addr,
      .rd_data,
      .sel_valid(s_valid),
      .sel_ready(s_ready),
      .sel_idx(s_idx),
      .sel_x(s_x),
      .done(pass_done)
  );

  asp_fifo #(
      .WIDTH(`IDX_W + `ACT_W),
      .DEPTH(`SEL_DEPTH)
  ) u_sels (
      .clk,
      .rst_n,
      .push_valid(s_valid),
      .push_ready(s_ready),
      .push_data ({s_idx, s_x}),
      .pop_valid (q_valid),
      .pop_ready (q_ready),
      .pop_data  ({q_idx, q_x}),
      .count     (q_count)
  );

  tkm_fetch u_fetch (
      .clk,
      .rst_n,
      .go,
      .base,
      .sel_valid(q_valid),
      .sel_ready(q_ready),
      .sel_idx(q_idx),
      .sel_x(q_x),
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .col_end,
      .mac_idle,
      .draining(state_q == S_DRAIN),
      .drain_go,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .drain_done
  );

  // The pass ends at its last element or is stopped with the frame's last column, so
  // its done pulse is not needed.
  logic unused;
  assign unused = &{1'b0, pass_done, q_count};

endmodule : tkm_back
