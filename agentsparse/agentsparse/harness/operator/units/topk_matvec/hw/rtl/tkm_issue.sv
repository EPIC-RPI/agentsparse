// Module:     tkm_issue
// Function:   Turns each selected column into its read requests: column j lies at
//             base + j * N_OUT bytes and is read as COL_BEATS / REQ_BEATS requests of
//             REQ_BEATS beats (one tag, so responses return in request order). A column
//             starts only when the column FIFO takes its activation: that FIFO's depth
//             is the credit that bounds the columns in flight.
// Golden:     model/tkm.py::column_requests
// Latency:    a selection taken in cycle t has its first request valid in t+2; then one
//             request per cycle while req_ready
// Interfaces: base (weights' byte address, page aligned, stable during a frame);
//             sel_valid/sel_ready/sel_idx/sel_x (selections in, from a FIFO);
//             col_valid/col_ready/col_x (activation of each started column, to a FIFO);
//             req_valid/req_ready/req_addr/req_beats/req_tag (read requests out)
// Parameters: N_OUT, W_W, ACT_W, IDX_W, BEAT_W, BEAT_BYTES, MAX_BURST, ADDR_W,
//             BEATS_W, TAG_W
`include "params.svh"
`include "mp_params.svh"

module tkm_issue (
    input logic clk,
    input logic rst_n,

    input logic [`MP_ADDR_W-1:0] base,

    input  logic                     sel_valid,
    output logic                     sel_ready,
    input  logic        [`IDX_W-1:0] sel_idx,
    input  logic signed [`ACT_W-1:0] sel_x,

    output logic                     col_valid,
    input  logic                     col_ready,
    output logic signed [`ACT_W-1:0] col_x,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag
);

  localparam int unsigned COL_BEATS = `N_OUT * `W_W / `MP_BEAT_W;  // beats per column
  localparam int unsigned REQ_BEATS = (COL_BEATS < `MP_MAX_BURST) ? COL_BEATS
      : `MP_MAX_BURST;  // beats per request
  localparam int unsigned RPC = COL_BEATS / REQ_BEATS;  // requests per column
  localparam int unsigned RPC_W = $clog2(RPC + 1);  // bits of a request count 0..RPC
  localparam int unsigned COL_SHIFT = $clog2(`N_OUT * `W_W / 8);  // log2 column bytes

  logic busy_q, busy_d;  // a column's requests are being issued
  logic [RPC_W-1:0] left_q, left_d;  // its requests not yet loaded
  logic [`MP_ADDR_W-1:0] next_q, next_d;  // address of its next request
  logic rv_q, rv_d;  // request register holds a request
  logic [`MP_ADDR_W-1:0] ra_q, ra_d;
  logic take, load;

  assign col_valid = !busy_q && sel_valid;
  assign col_x = sel_x;
  assign sel_ready = !busy_q && col_ready;
  assign take = sel_valid && sel_ready;  // the column starts (and enters the FIFO)
  assign load = busy_q && (!rv_q || req_ready);  // its next request enters the register

  assign req_valid = rv_q;
  assign req_addr = ra_q;
  assign req_beats = `MP_BEATS_W'(REQ_BEATS);
  assign req_tag = '0;

  always_comb begin
    busy_d = busy_q;
    left_d = left_q;
    next_d = next_q;
    rv_d   = rv_q && !req_ready;
    ra_d   = ra_q;
    if (load) begin
      rv_d   = 1'b1;
      ra_d   = next_q;
      next_d = next_q + `MP_ADDR_W'(REQ_BEATS * `MP_BEAT_BYTES);
      left_d = left_q - 1'b1;
      busy_d = (left_q != RPC_W'(1));
    end
    if (take) begin
      busy_d = 1'b1;
      left_d = RPC_W'(RPC);
      next_d = base + (`MP_ADDR_W'(sel_idx) << COL_SHIFT);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy_q <= 1'b0;
      left_q <= '0;
      next_q <= '0;
      rv_q   <= 1'b0;
      ra_q   <= '0;
    end else begin
      busy_q <= busy_d;
      left_q <= left_d;
      next_q <= next_d;
      rv_q   <= rv_d;
      ra_q   <= ra_d;
    end
  end

endmodule : tkm_issue
