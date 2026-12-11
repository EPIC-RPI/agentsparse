// Module:     l4_xchk
// Function:   Checks the activation frame a LOADX passes against its command: the frame
//             is bad when it is a stub (one word, or n = 0), malformed by the lane groups'
//             own rule (l4_xload: magic, n a positive multiple of 64 at most D_IN_MAX, n / 32
//             code words, a site above 8 bits), or its n is not the command's length.
// Golden:     model/l4c.py::xcheck
// Latency:    0 (combinational) from the frame's last word to bad
// Interfaces: word [valid-only]: w_valid, w_data, w_last (each word of the frame as the
//               gate hands it on);
//             command [static]: n_exp (the LOADX's arg0, held over its frame);
//             verdict [level]: bad (read in the cycle of the frame's last word)
// Parameters: BEAT_W, N_W, SITE_W, D_IN_MAX, XWORD_CODES, LANES

`include "params.svh"

module l4_xchk #(
    parameter int unsigned BEAT_W   = `BEAT_W,       // activation word bits
    parameter int unsigned N_W      = `N_W,          // the header's n field
    parameter int unsigned SITE_W   = `SITE_W,       // site bits the groups keep
    parameter int unsigned D_IN_MAX = `D_IN_MAX,     // largest n
    parameter int unsigned CODES    = `XWORD_CODES,  // codes a word (32)
    parameter int unsigned LANES    = `LANES         // n is a multiple of this (64)
) (
    input logic clk,
    input logic rst_n,

    input logic              w_valid,
    input logic [BEAT_W-1:0] w_data,
    input logic              w_last,

    input logic [N_W-1:0] n_exp,

    output logic bad
);

  // the S8 header (decode-kernel contract 3.2)
  localparam int unsigned SITE_LSB = 48;  // [63:48] site
  localparam int unsigned SITE_HI_W = 16 - SITE_W;  // the field's bits the groups drop
  localparam int unsigned N_LSB = 64;  // [95:64] n
  localparam int unsigned MAGIC_LSB = 96;  // [127:96] magic
  localparam int unsigned MAGIC_W = 32;
  localparam logic [MAGIC_W-1:0] MAGIC_X = 32'h5851_0001;  // the activation magic
  localparam int unsigned LANE_SH = $clog2(LANES);  // n / 64
  localparam int unsigned WORD_SH = $clog2(CODES);  // n / 32: code words of a frame

  logic hdr_q;  // the next word is a frame's header
  logic err_q;  // the header was bad
  logic [N_W-1:0] n_q, wcnt_q, h_n;
  logic h_take, d_take, f_end, h_site_hi, h_bad, cnt_ok;

  logic unused_w;  // the header's s_x, z, a4 and low site byte and the codes are not checked
  assign unused_w = &{1'b0, w_data[BEAT_W-1:MAGIC_LSB+MAGIC_W], w_data[SITE_LSB+SITE_W-1:0]};

  assign h_take = w_valid && hdr_q;
  assign d_take = w_valid && !hdr_q;
  assign f_end = w_valid && w_last;

  assign h_n = w_data[N_LSB+:N_W];
  assign h_site_hi = w_data[SITE_LSB+SITE_W+:SITE_HI_W] != '0;
  assign h_bad = (w_data[MAGIC_LSB+:MAGIC_W] != MAGIC_X) || (h_n == '0) ||
      (h_n[LANE_SH-1:0] != '0) || (h_n > N_W'(D_IN_MAX)) || h_site_hi || (h_n != n_exp);
  assign cnt_ok = (wcnt_q + N_W'(1)) == (n_q >> WORD_SH);
  // a header that ends its frame carries no code: a stub
  assign bad = hdr_q ? (h_bad || w_last) : (err_q || !cnt_ok);

  always_ff @(posedge clk) begin
    if (!rst_n) hdr_q <= 1'b1;
    else if (f_end) hdr_q <= 1'b1;
    else if (h_take) hdr_q <= 1'b0;
  end

  always_ff @(posedge clk) begin
    if (h_take) begin
      n_q    <= h_n;
      err_q  <= h_bad;
      wcnt_q <= '0;
    end else if (d_take) begin
      wcnt_q <= wcnt_q + N_W'(1);
    end
  end

endmodule : l4_xchk
