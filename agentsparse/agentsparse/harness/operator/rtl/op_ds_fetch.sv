// Module:     op_ds_fetch
// Function:   The request side of op_dense_small: with the bias flag, one request for the
//             bias operand, then a fence until its beats have arrived; then, per frame,
//             the weight columns 0..nb*32-1 of the weight operand in maximum-length
//             sequential requests (cut at frame and page ends), cfg_frames times.
// Golden:     model/dense_small.py::requests
// Latency:    first request 1 cycle after start (bias: the weights follow the fence)
// Interfaces: start (pulse), frames, nb (input beats per frame), bias, w_base, b_base
//             (stable for the call); bias_loaded (from op_ds_mac: the fence); req_valid/
//             req_ready/req_addr/req_beats/req_tag (requests out, tag 0)
// Parameters: ADDR_W, BEAT_BYTES, MAX_BURST, BEATS_W, TAG_W, PAGE_BEATS, FRAMES_W,
//             DS_NB_W, DS_OUT_BEATS, DS_LANES
`include "mp_params.svh"
`include "op_params.svh"

module op_ds_fetch (
    input logic clk,
    input logic rst_n,

    input logic                    start,
    input logic [`OP_FRAMES_W-1:0] frames,
    input logic [ `OP_DS_NB_W-1:0] nb,
    input logic                    bias,
    input logic [  `MP_ADDR_W-1:0] w_base,
    input logic [  `MP_ADDR_W-1:0] b_base,
    input logic                    bias_loaded,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag
);

  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits
  localparam int unsigned PAGE_BITS = $clog2(`MP_PAGE_BEATS);  // beat-in-page address bits
  localparam int unsigned LANE_BITS = $clog2(`OP_DS_LANES);  // columns per input beat, log2
  localparam int unsigned COLS_W = `OP_DS_NB_W + LANE_BITS;  // weight beats per frame bits

  typedef enum logic [1:0] {
    IDLE,
    BIAS,
    FENCE,
    WEIGHTS
  } state_e;

  state_e state_q, state_d;
  logic [`MP_ADDR_W-1:0] addr_q, addr_d;  // next weight request address
  logic [COLS_W-1:0] fleft_q, fleft_d;  // weight beats of this frame not yet requested
  logic [`OP_FRAMES_W-1:0] frames_q, frames_d;  // frames not yet fully requested
  logic [ COLS_W-1:0] cols;  // weight beats (columns) per frame
  logic [PAGE_BITS:0] page_left;  // beats from addr_q to the end of its page
  logic [ COLS_W-1:0] beats;  // this weight request's length
  logic fire, frame_end;  // frame_end: this request takes the frame's last columns

  assign cols = COLS_W'(nb) << LANE_BITS;  // one weight beat per activation

  always_comb begin
    page_left = (PAGE_BITS + 1)'(`MP_PAGE_BEATS) - {1'b0, addr_q[BB_BITS+:PAGE_BITS]};
    beats = COLS_W'(`MP_MAX_BURST);
    if (fleft_q < beats) beats = fleft_q;
    if (COLS_W'(page_left) < beats) beats = COLS_W'(page_left);
  end

  assign req_valid = (state_q == BIAS) || (state_q == WEIGHTS);
  assign req_addr  = (state_q == BIAS) ? b_base : addr_q;
  assign req_beats = (state_q == BIAS) ? `MP_BEATS_W'(`OP_DS_OUT_BEATS) : `MP_BEATS_W'(beats);
  assign req_tag   = '0;
  assign fire      = req_valid && req_ready;
  // beats == fleft_q, as two compares side by side (not after the min): shorter path
  assign frame_end = (fleft_q <= COLS_W'(`MP_MAX_BURST)) && (fleft_q <= COLS_W'(page_left));

  always_comb begin
    state_d  = state_q;
    addr_d   = addr_q;
    fleft_d  = fleft_q;
    frames_d = frames_q;
    unique case (state_q)
      IDLE: begin
        if (start && frames != '0 && nb != '0) begin
          addr_d   = w_base;
          fleft_d  = cols;
          frames_d = frames;
          state_d  = bias ? BIAS : WEIGHTS;
        end
      end
      BIAS:  if (fire) state_d = FENCE;
      FENCE: if (bias_loaded) state_d = WEIGHTS;
      default: begin  // WEIGHTS
        if (fire && frame_end) begin  // the frame's last request
          addr_d   = w_base;
          fleft_d  = cols;
          frames_d = frames_q - `OP_FRAMES_W'(1);
          if (frames_q == `OP_FRAMES_W'(1)) state_d = IDLE;
        end else if (fire) begin
          addr_d  = addr_q + (`MP_ADDR_W'(beats) << BB_BITS);
          fleft_d = fleft_q - beats;
        end
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q  <= IDLE;
      addr_q   <= '0;
      fleft_q  <= '0;
      frames_q <= '0;
    end else begin
      state_q  <= state_d;
      addr_q   <= addr_d;
      fleft_q  <= fleft_d;
      frames_q <= frames_d;
    end
  end

endmodule : op_ds_fetch
