// Module:     tkm_front
// Function:   The front half of the unit, one frame at a time: the loader takes the
//             frame into an activation-buffer slot and fills the histogram, the scan finds
//             (T, take), and the frame is handed to the back (slot, T, take). Frames
//             alternate between the two slots; the next frame is loaded only once the
//             back has taken this one, so the back's slot is never overwritten.
// Golden:     model/tkm.py::front_frame
// Golden-timing: model/tkm.py::front_cycles
// Latency:    hand-off N_IN + (MAX_MAG - T + 1) + 3 cycles after the frame's go with the
//             input always valid (dense: IN_WORDS + 3, no histogram and no scan)
// Interfaces: start (pulse: a call of `frames` frames; k, dense stable until the last
//             hand-off); in_valid/in_ready/in_data/in_last (input stream); wr_en/wr_addr/
//             wr_data (activation buffer write port); hf_valid/hf_ready/hf_slot/hf_thr/
//             hf_take (hand-off stream to the back)
// Parameters: FRAMES_W, CNT_W, MAG_W, IN_W, ACT_AW, N_BINS
`include "params.svh"

module tkm_front (
    input logic clk,
    input logic rst_n,

    input logic                 start,
    input logic [`FRAMES_W-1:0] frames,
    input logic [   `CNT_W-1:0] k,
    input logic                 dense,

    input  logic             in_valid,
    output logic             in_ready,
    input  logic [`IN_W-1:0] in_data,
    input  logic             in_last,

    output logic               wr_en,
    output logic [`ACT_AW-1:0] wr_addr,
    output logic [  `IN_W-1:0] wr_data,

    output logic              hf_valid,
    input  logic              hf_ready,
    output logic              hf_slot,
    output logic [`MAG_W-1:0] hf_thr,
    output logic [`CNT_W-1:0] hf_take
);

  typedef enum logic [1:0] {
    S_IDLE,  // no call
    S_LOAD,  // the loader takes the frame
    S_SCAN,  // the scan walks the histogram
    S_HAND   // (slot, T, take) offered to the back
  } state_e;

  state_e state_q, state_d;
  logic [`FRAMES_W-1:0] left_q, left_d;  // frames of the call not yet handed off
  logic slot_q, slot_d;  // slot of the frame being loaded
  logic go, loaded, scan_start, scan_done, scan_fewer, mag_valid;
  logic [`MAG_W-1:0] mag, rd_bin;
  logic [`CNT_W-1:0] rd_count;

  always_comb begin
    state_d = state_q;
    left_d = left_q;
    slot_d = slot_q;
    go = 1'b0;
    scan_start = 1'b0;
    case (state_q)
      S_IDLE:
      if (start && frames != '0) begin
        {go, state_d} = {1'b1, S_LOAD};
        left_d = frames;
        slot_d = 1'b0;
      end
      S_LOAD:
      if (loaded && dense) state_d = S_HAND;
      else if (loaded) {scan_start, state_d} = {1'b1, S_SCAN};
      S_SCAN: if (scan_done) state_d = S_HAND;
      S_HAND:
      if (hf_ready) begin
        left_d = left_q - 1'b1;
        slot_d = !slot_q;
        if (left_q == `FRAMES_W'(1)) state_d = S_IDLE;
        else {go, state_d} = {1'b1, S_LOAD};
      end
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      left_q  <= '0;
      slot_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      left_q  <= left_d;
      slot_q  <= slot_d;
    end
  end

  assign hf_valid = (state_q == S_HAND);
  assign hf_slot  = slot_q;

  tkm_loader u_loader (
      .clk,
      .rst_n,
      .go,
      .slot(slot_q),
      .dense,
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .wr_en,
      .wr_addr,
      .wr_data,
      .mag_valid,
      .mag,
      .loaded
  );

  // The histogram and the k-th-largest scan are the library's (asp_histogram,
  // asp_kth_scan): one counter per magnitude 0..MAX_MAG, then a walk down the bins.
  asp_histogram #(
      .N_BINS(`N_BINS),
      .CNT_W (`CNT_W)
  ) u_hist (
      .clk,
      .rst_n,
      .clear   (go),
      .in_valid(mag_valid),
      .in_mag  (mag),
      .rd_bin,
      .rd_count
  );

  asp_kth_scan #(
      .N_BINS(`N_BINS),
      .CNT_W (`CNT_W)
  ) u_scan (
      .clk,
      .rst_n,
      .start(scan_start),
      .k,
      .rd_bin,
      .rd_count,
      .done (scan_done),
      .thr  (hf_thr),
      .take (hf_take),
      .fewer(scan_fewer)
  );

  logic unused_fewer;  // 1 <= k <= N_IN: the bins always hold k elements
  assign unused_fewer = scan_fewer;

endmodule : tkm_front
