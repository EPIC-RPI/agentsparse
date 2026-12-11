// Module:     l4_rowctl
// Function:   Row control of a run: alternates the load and run phases (CHOSEN IN U1,
//             U1), lays each row out by its own header's d_in (U10), classifies each
//             weight beat (header, mantissa, code; the head's high and low passes),
//             writes mantissa words to their buffer, issues the RAM read addresses of each
//             code beat, ends the run at w_last or its declared count (U4) and gives each
//             beat's descriptor to the datapath.
// Golden:     model/l4.py::beat_plan
// Latency:    0 (combinational) from a weight beat to w_ready, the RAM addresses and the
//             descriptor; one beat per cycle while credit_ok holds at each header
// Interfaces: go [stream]: go_valid, go_ready (the run is commanded: it starts at this
//               handshake, once its vector is loaded; REVISED K1, run_go);
//             start [pulse]: run_start (the cycle the run starts: cfg_* are read);
//             load [req/resp]: load_en -> load_done, x_err (x_err the loaded vector's,
//               held for the run);
//             reload [level]: x_wait (an activation word waits at the loader: it is
//               loaded before any go is taken, and its vector replaces the one held);
//             credit [level]: credit_ok;
//             run [level]: count_on, last_row, empty, hdr_err (hdr_err: the check of the
//               header word on bt_data);
//             w [stream]: w_valid, w_ready, w_data, w_last;
//             beat [level]: bt_data (the beat taken, or zero for a run of no rows, whose
//               frame's first beat it takes; REVISED K1);
//             events [pulse]: hdr_take, row_done, run_cut (run_cut: the run ended before
//               w_last, so l4_wdrain drops the frame's rest; REVISED K1);
//             mantissa write [memory]: mw_en, mw_addr;
//             ram read [memory]: xr_addr, mr_addr;
//             slice [valid-only]: sl_valid, sl_lo, sl_zero, d_first, d_last, d_end, d_frm,
//               d_cnt, d_shift, d_msel, d_head, d_mrow
// Parameters: BEAT_W, M_W, XRAM_AW, MRAM_AW, NCODE_W, BCNT_W, DIN_W, D_IN_MAX

`include "params.svh"

module l4_rowctl #(
    parameter  int unsigned BEAT_W   = `BEAT_W,                    // beat bits
    parameter  int unsigned M_W      = `M_W,                       // mantissa bits
    parameter  int unsigned XRAM_AW  = `XRAM_AW,                   // activation RAM address bits
    parameter  int unsigned MRAM_AW  = `MRAM_AW,                   // mantissa buffer address bits
    parameter  int unsigned NCODE_W  = `NCODE_W,                   // bits of d_in / 64
    parameter  int unsigned BCNT_W   = `BCNT_W,                    // beat counter bits
    parameter  int unsigned DIN_W    = `DIN_W,                     // the proposed d_in field's bits
    parameter  int unsigned D_IN_MAX = `D_IN_MAX,                  // largest d_in
    localparam int unsigned MSEL_W   = $clog2(BEAT_W / (2 * M_W))  // code beats a word: 8
) (
    input logic clk,
    input logic rst_n,

    input  logic go_valid,
    output logic go_ready,
    output logic run_start,

    output logic load_en,
    input  logic load_done,
    input  logic x_err,
    input  logic x_wait,

    input logic credit_ok,
    input logic count_on,
    input logic last_row,
    input logic empty,
    input logic hdr_err,

    input  logic              w_valid,
    output logic              w_ready,
    input  logic [BEAT_W-1:0] w_data,
    input  logic              w_last,

    output logic [BEAT_W-1:0] bt_data,
    output logic              hdr_take,
    output logic              row_done,
    output logic              run_cut,

    output logic               mw_en,
    output logic [MRAM_AW-1:0] mw_addr,
    output logic [XRAM_AW-1:0] xr_addr,
    output logic [MRAM_AW-1:0] mr_addr,

    output logic              sl_valid,
    output logic              sl_lo,
    output logic              sl_zero,
    output logic              d_first,
    output logic              d_last,
    output logic              d_end,
    output logic              d_frm,
    output logic              d_cnt,
    output logic              d_shift,
    output logic [MSEL_W-1:0] d_msel,
    output logic              d_head,
    output logic [   M_W-1:0] d_mrow
);

  // the weight row header (decode-kernel contract 3.3; d_in PROPOSED, U10)
  localparam int unsigned HEAD_BIT = 57;  // [57] head
  localparam int unsigned MROW_LSB = 64;  // [79:64] m_row
  localparam int unsigned DIN_LSB = 96;  // [111:96] d_in
  localparam int unsigned COL_SH = 6;  // d_in = 64 * n64
  localparam int unsigned NMANT_W = NCODE_W - MSEL_W + 1;  // mantissa words a row: bits
  localparam logic [NCODE_W:0] MSEL_ROUND = (1 << MSEL_W) - 1;  // ceil(n64 / 8)

  typedef enum logic [2:0] {
    LOAD,
    WAIT,  // the vector is loaded; the run waits for its command (go) or another vector
    HDR,
    MANT,
    CODE
  } state_e;
  state_e state_d, state_q;

  logic is_load, is_wait, is_hdr, is_mant, is_code, virt, take, beat, wl;
  logic mant_last, code_last, in_lo, end_row, run_end, cnt_clr, cnt_inc;
  logic h_head, h_dok;
  logic [DIN_W-1:0] h_din;
  logic [NCODE_W-1:0] h_n64, n64_q;
  logic [NMANT_W-1:0] h_nmant, nmant_q;
  logic [BCNT_W-1:0] cnt_q, ncode, lo_idx;
  logic head_q, bad_q, row_bad;
  logic [M_W-1:0] mrow_q;

  assign is_load = state_q == LOAD;
  assign is_wait = state_q == WAIT;
  assign is_hdr = state_q == HDR;
  assign is_mant = state_q == MANT;
  assign is_code = state_q == CODE;
  assign load_en = is_load;
  // a waiting activation word goes first: its frame was sent before this go
  assign go_ready = ((is_load && load_done) || is_wait) && !x_wait;
  assign run_start = go_valid && go_ready;

  // a run of no rows takes its frame's first beat as one beat of zeros (REVISED K1)
  assign virt = is_hdr && empty;
  assign w_ready = is_hdr ? credit_ok : (is_mant || is_code);
  assign take = w_valid && w_ready;
  assign beat = take;
  assign wl = w_last && !virt;
  assign bt_data = virt ? '0 : w_data;
  assign hdr_take = beat && is_hdr;

  assign h_din = bt_data[DIN_LSB+:DIN_W];
  assign h_n64 = h_din[COL_SH+:NCODE_W];
  assign h_dok = (h_din[COL_SH-1:0] == '0) && (h_din != '0) && (h_din <= DIN_W'(D_IN_MAX));
  assign h_nmant = NMANT_W'(({1'b0, h_n64} + MSEL_ROUND) >> MSEL_W);
  assign h_head = bt_data[HEAD_BIT];
  assign row_bad = hdr_err || x_err;  // a flagged row's weights count as zero

  assign ncode = head_q ? BCNT_W'({n64_q, 1'b0}) : BCNT_W'(n64_q);
  assign mant_last = cnt_q == BCNT_W'(nmant_q - NMANT_W'(1));
  assign code_last = cnt_q == ncode - BCNT_W'(1);
  assign in_lo = head_q && (cnt_q >= BCNT_W'(n64_q));
  assign lo_idx = in_lo ? cnt_q - BCNT_W'(n64_q) : cnt_q;

  // a row ends at its last code beat, at w_last, or at a header it cannot lay out
  assign end_row = virt || wl || (is_hdr && !h_dok) || (is_code && code_last);
  assign run_end = virt || wl || last_row;
  assign row_done = beat && end_row;
  assign run_cut = row_done && run_end && !w_last;

  assign sl_valid = beat && (is_code || end_row);
  assign sl_zero = !is_code || bad_q;
  assign sl_lo = is_code && in_lo;
  assign d_first = !is_code || (cnt_q == '0);
  assign d_last = end_row;
  assign d_end = end_row && run_end;  // the run's last row ends with this beat
  assign d_frm = wl && !(is_code && code_last);
  assign d_cnt = virt || (count_on && end_row && run_end && (wl != last_row));
  assign d_shift = is_code && head_q && !in_lo;
  assign d_msel = cnt_q[MSEL_W-1:0];
  assign d_head = head_q;
  assign d_mrow = mrow_q;

  assign mw_en = take && is_mant;
  assign mw_addr = cnt_q[MRAM_AW-1:0];
  assign xr_addr = lo_idx[XRAM_AW-1:0];
  assign mr_addr = MRAM_AW'(cnt_q >> MSEL_W);
  logic unused_lo_idx;  // a pass has at most 2^XRAM_AW code beats
  assign unused_lo_idx = &{1'b0, lo_idx};

  assign cnt_clr = hdr_take || row_done || (beat && is_mant && mant_last);
  assign cnt_inc = beat && (is_mant || is_code);

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      LOAD: if (load_done) state_d = x_wait ? LOAD : (go_valid ? HDR : WAIT);
      WAIT:
      if (x_wait) state_d = LOAD;  // a second vector before the run replaces the first
      else if (go_valid) state_d = HDR;
      HDR:
      if (beat) begin
        if (end_row) state_d = run_end ? LOAD : HDR;
        else state_d = h_head ? CODE : MANT;
      end
      MANT:
      if (beat) begin
        if (end_row) state_d = run_end ? LOAD : HDR;
        else if (mant_last) state_d = CODE;
      end
      CODE: if (beat && end_row) state_d = run_end ? LOAD : HDR;
      default: state_d = LOAD;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= LOAD;
    else state_q <= state_d;
  end

  always_ff @(posedge clk) begin
    if (hdr_take) begin
      n64_q   <= h_n64;
      nmant_q <= h_nmant;
      head_q  <= h_head;
      mrow_q  <= bt_data[MROW_LSB+:M_W];
      bad_q   <= row_bad;
    end
    if (cnt_clr) cnt_q <= '0;
    else if (cnt_inc) cnt_q <= cnt_q + BCNT_W'(1);
  end

endmodule : l4_rowctl
