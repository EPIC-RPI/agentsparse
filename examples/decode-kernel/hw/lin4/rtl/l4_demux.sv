// Module:     l4_demux
// Function:   The stream harness's adapter (CHOSEN IN U1, U2): a frame's first word (the
//             activation header) and the ceil(n / 32) code words after it go to the
//             activation stream x, x_last on the last of them; the frame's remaining
//             words go to the weight stream w, w_last = in_last; a frame that ends inside
//             its activation part gives w one zero word with w_last, so the run it starts
//             ends with a flagged row (S1).
// Golden:     model/l4.py::demux
// Latency:    0 (combinational): a word passes in the cycle it is taken
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_last;
//             x [stream]: x_valid, x_ready, x_data, x_last;
//             w [stream]: w_valid, w_ready, w_data, w_last (in ZERO: w_valid without a
//               word of in)
// Parameters: BEAT_W, N_W, XWORD_CODES

`include "params.svh"

module l4_demux #(
    parameter int unsigned BEAT_W = `BEAT_W,      // word bits
    parameter int unsigned N_W    = `N_W,         // the header's n field
    parameter int unsigned CODES  = `XWORD_CODES  // codes a word (32)
) (
    input logic clk,
    input logic rst_n,

    input  logic              in_valid,
    output logic              in_ready,
    input  logic [BEAT_W-1:0] in_data,
    input  logic              in_last,

    output logic              x_valid,
    input  logic              x_ready,
    output logic [BEAT_W-1:0] x_data,
    output logic              x_last,

    output logic              w_valid,
    input  logic              w_ready,
    output logic [BEAT_W-1:0] w_data,
    output logic              w_last
);

  localparam int unsigned N_LSB = 64;  // [95:64] n of the S8 header
  localparam int unsigned WORD_SH = $clog2(CODES);  // codes a word, log2
  localparam logic [N_W-1:0] ROUND = N_W'(CODES - 1);  // for ceil(n / 32)

  typedef enum logic [1:0] {
    HDR,
    XDAT,
    WRUN,
    ZERO
  } state_e;
  state_e state_d, state_q;

  logic is_w, is_zero, take, h_none, x_end;
  logic [N_W-1:0] h_words, cnt_q, cnt_d;  // code words still owed to x

  assign is_w     = state_q == WRUN;
  assign is_zero  = state_q == ZERO;
  assign in_ready = is_zero ? 1'b0 : (is_w ? w_ready : x_ready);
  assign take     = in_valid && in_ready;
  assign x_valid  = in_valid && !is_w && !is_zero;
  assign w_valid  = (in_valid && is_w) || is_zero;
  assign x_data   = in_data;
  assign w_data   = is_zero ? '0 : in_data;
  assign w_last   = in_last || is_zero;

  assign h_words  = (in_data[N_LSB+:N_W] + ROUND) >> WORD_SH;
  assign h_none   = h_words == '0;
  assign x_end    = (state_q == HDR) ? h_none : (cnt_q == N_W'(1));
  assign x_last   = x_end || in_last;
  assign cnt_d    = (state_q == HDR) ? h_words : cnt_q - N_W'(1);

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      HDR, XDAT:
      if (take) begin
        if (in_last) state_d = ZERO;
        else if (x_end) state_d = WRUN;
        else state_d = XDAT;
      end
      WRUN: if (take && in_last) state_d = HDR;
      ZERO: if (w_ready) state_d = HDR;
      default: state_d = HDR;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= HDR;
    else state_q <= state_d;
  end

  always_ff @(posedge clk) begin
    if (take) cnt_q <= cnt_d;
  end

endmodule : l4_demux
