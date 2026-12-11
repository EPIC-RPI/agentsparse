// Module:     l4_xload
// Function:   Loads an activation frame (S8) into the activation RAM: takes the header's
//             zero point, site and length, forms the 32 operands code - z of each code
//             word, and writes a RAM row of 64 operands when a pair of code words is
//             complete; flags a malformed frame, a site above 8 bits included (CHOSEN IN
//             U1, U7).
// Golden:     model/l4.py::xload
// Latency:    1 cycle from the frame's last word to done (the RAM row of the last pair is
//             written in the cycle its second word is taken)
// Interfaces: enable [level]: load_en (the lane group is between runs);
//             x [stream]: x_valid, x_ready, x_data, x_last;
//             ram write [memory]: xw_en, xw_addr, xw_data;
//             loaded [level]: done, n64, site, x_err (done high one cycle; the fields
//               held until the next frame's header)
// Parameters: BEAT_W, XD_W, XRAM_AW, XRAM_W, NCODE_W, SITE_W, N_W, D_IN_MAX,
//             XWORD_CODES, LANES

`include "params.svh"

module l4_xload #(
    parameter int unsigned BEAT_W   = `BEAT_W,       // stream word bits
    parameter int unsigned XD_W     = `XD_W,         // operand bits
    parameter int unsigned XRAM_AW  = `XRAM_AW,      // RAM address bits
    parameter int unsigned XRAM_W   = `XRAM_W,       // RAM row bits
    parameter int unsigned NCODE_W  = `NCODE_W,      // bits of n / 64
    parameter int unsigned SITE_W   = `SITE_W,       // site bits handed on
    parameter int unsigned N_W      = `N_W,          // the header's n field
    parameter int unsigned D_IN_MAX = `D_IN_MAX,     // largest n
    parameter int unsigned CODES    = `XWORD_CODES,  // codes a word (32)
    parameter int unsigned LANES    = `LANES         // operands a RAM row (64)
) (
    input logic clk,
    input logic rst_n,

    input logic load_en,

    input  logic              x_valid,
    output logic              x_ready,
    input  logic [BEAT_W-1:0] x_data,
    input  logic              x_last,

    output logic               xw_en,
    output logic [XRAM_AW-1:0] xw_addr,
    output logic [ XRAM_W-1:0] xw_data,

    output logic               done,
    output logic [NCODE_W-1:0] n64,
    output logic [ SITE_W-1:0] site,
    output logic               x_err
);

  // the S8 header (decode-kernel contract 3.2)
  localparam int unsigned CODE_W = BEAT_W / CODES;  // bits of a code (8)
  localparam int unsigned Z_LSB = 32;  // [39:32] z
  localparam int unsigned SITE_LSB = 48;  // [63:48] site: its low SITE_W bits are kept
  localparam int unsigned SITE_HI_W = 16 - SITE_W;  // the field's bits above them: 0
  localparam int unsigned N_LSB = 64;  // [95:64] n
  localparam int unsigned MAGIC_LSB = 96;  // [127:96] magic
  localparam int unsigned MAGIC_W = 32;
  localparam logic [MAGIC_W-1:0] MAGIC_X = 32'h5851_0001;  // the activation magic
  localparam int unsigned LANE_SH = $clog2(LANES);  // n / 64
  localparam int unsigned WORD_SH = $clog2(CODES);  // n / 32: code words of a frame
  localparam int unsigned HALF_W = CODES * XD_W;  // one code word's operands

  typedef enum logic [1:0] {
    HDR,
    DATA,
    DONE
  } state_e;
  state_e state_d, state_q;

  logic take, hdr_take, data_take, half_load, odd;
  logic [CODE_W-1:0] z_q;
  logic [N_W-1:0] n_q, h_n, wcnt_q;
  logic [SITE_W-1:0] site_q;
  logic err_q, h_bad, h_err, cnt_ok, last_err, h_site_hi;
  logic [HALF_W-1:0] xd_word, half_q;  // a word's operands; the pair's first word's

  assign x_ready = load_en && (state_q != DONE);
  assign take = x_valid && x_ready;
  assign hdr_take = take && (state_q == HDR);
  assign data_take = take && (state_q == DATA);
  assign half_load = data_take && !odd;
  assign odd = wcnt_q[0];

  assign h_n = x_data[N_LSB+:N_W];
  // a site above SITE_W bits names no matrix: flagged, not cut to its low byte (a review)
  assign h_site_hi = x_data[SITE_LSB+SITE_W+:SITE_HI_W] != '0;
  assign h_bad = (x_data[MAGIC_LSB+:MAGIC_W] != MAGIC_X) || (h_n == '0) ||
      (h_n[LANE_SH-1:0] != '0) || (h_n > N_W'(D_IN_MAX)) || h_site_hi;
  assign h_err = h_bad || x_last;  // a header that ends the frame holds no code
  assign cnt_ok = (wcnt_q + N_W'(1)) == (n_q >> WORD_SH);
  assign last_err = err_q || !cnt_ok;

  for (genvar i = 0; i < CODES; i++) begin : g_op
    assign xd_word[i*XD_W+:XD_W] = XD_W'(x_data[i*CODE_W+:CODE_W]) - XD_W'(z_q);
  end

  assign xw_en   = data_take && odd;
  assign xw_addr = wcnt_q[XRAM_AW:1];
  assign xw_data = {xd_word, half_q};

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      HDR:     if (take) state_d = x_last ? DONE : DATA;
      DATA:    if (take && x_last) state_d = DONE;
      DONE:    state_d = HDR;
      default: state_d = HDR;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= HDR;
    else state_q <= state_d;
  end

  always_ff @(posedge clk) begin
    if (hdr_take) begin
      z_q    <= x_data[Z_LSB+:CODE_W];
      n_q    <= h_n;
      site_q <= x_data[SITE_LSB+:SITE_W];
      err_q  <= h_err;
      wcnt_q <= '0;
    end else if (data_take) begin
      wcnt_q <= wcnt_q + N_W'(1);
      if (x_last) err_q <= last_err;
    end
    if (half_load) half_q <= xd_word;
  end

  assign done  = state_q == DONE;
  assign n64   = n_q[LANE_SH+:NCODE_W];
  assign site  = site_q;
  assign x_err = err_q;

endmodule : l4_xload
