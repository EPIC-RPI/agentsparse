// Module:     spa_deq
// Function:   One lane of dequantization: the int8 operand of a stored byte read at
//             2 x np bits. MODE_RAW: the byte as int8 (sink and tail pages); MODE_LEVELS:
//             a page-local key code, lo + floor((2 r L + 255) / 510) with r = hi - lo and
//             L the retained bits plus the pad, from the product rl = r L that spa_rl forms
//             a stage earlier (the divide is floor((r L + 127) / 255), by two adds and
//             shifts, exact for r L < 65535); MODE_TWOS / MODE_SIGNMAG:
//             the retained bits of a two's-complement or sign-magnitude byte plus the pad.
// Golden:     model/op_spa.py::deq_lane
// Latency:    0 (combinational)
// Interfaces: lane [static]: code, np, mode, lo, rl, val
// Parameters: PAD_PCT
`include "params.svh"

module spa_deq #(
    parameter int unsigned PAD_PCT = `PAD_PCT,  // the pad, percent of the dropped range
    parameter int unsigned BYTE_W  = 8,         // bits of a stored element (int8)
    parameter int unsigned NP_W    = 3,         // bits of the planes-read count (1..4)
    parameter int unsigned MODE_W  = 2          // bits of the lane mode
) (
    input  logic        [  BYTE_W-1:0] code,  // the stored byte (low bits of unread planes 0)
    input  logic        [    NP_W-1:0] np,    // planes read, 1..4 (bits = 2 np)
    input  logic        [  MODE_W-1:0] mode,  // 0 raw, 1 levels, 2 two's complement, 3 sign-mag.
    input  logic signed [  BYTE_W-1:0] lo,    // the page's channel minimum (levels)
    input  logic        [2*BYTE_W-1:0] rl,    // (hi - lo) L, from spa_rl (levels)
    output logic signed [  BYTE_W-1:0] val
);

  localparam int unsigned PCT = 100;  // PAD_PCT is a percentage
  localparam int unsigned PLANE_W = 2;  // bits of one plane
  localparam int unsigned NP_MAX = BYTE_W / PLANE_W;  // planes of a whole byte (4)
  // the pad of a read at 2, 4, 6 bits: floor(PAD_PCT (2^k - 1) / 100), k bits dropped
  localparam int unsigned DROP2 = BYTE_W - PLANE_W;  // dropped bits of a 2-bit read (6)
  localparam int unsigned DROP4 = BYTE_W - 2 * PLANE_W;  // of a 4-bit read (4)
  localparam int unsigned DROP6 = PLANE_W;  // of a 6-bit read (2)
  localparam logic [BYTE_W-1:0] PAD2 = BYTE_W'((PAD_PCT * ((1 << DROP2) - 1)) / PCT);
  localparam logic [BYTE_W-1:0] PAD4 = BYTE_W'((PAD_PCT * ((1 << DROP4) - 1)) / PCT);
  localparam logic [BYTE_W-1:0] PAD6 = BYTE_W'((PAD_PCT * ((1 << DROP6) - 1)) / PCT);
  localparam logic [BYTE_W-1:0] ONES = '1;  // a mask keeping every bit
  localparam logic [MODE_W-1:0] MODE_RAW = MODE_W'(0), MODE_LEVELS = MODE_W'(1);
  localparam logic [MODE_W-1:0] MODE_TWOS = MODE_W'(2);  // else sign-magnitude
  localparam int unsigned X_W = 2 * BYTE_W + 1;  // r L + 128 < 2^17
  localparam logic [X_W-1:0] ROUND = X_W'((1 << (BYTE_W - 1)) - 1);  // 127: the half step

  logic [BYTE_W-1:0] mask, kept, pad, mag;
  logic [X_W-1:0] x1, q;
  logic signed [BYTE_W:0] sum;

  always_comb begin
    mask = ONES;
    pad  = '0;
    if (np == NP_W'(1)) begin
      mask = ONES << DROP2;
      pad  = PAD2;
    end else if (np == NP_W'(2)) begin
      mask = ONES << DROP4;
      pad  = PAD4;
    end else if (np != NP_W'(NP_MAX)) begin
      mask = ONES << DROP6;
      pad  = PAD6;
    end
    kept = code & mask;
    // levels: x = r L + 127, then floor(x / 255) = (x + 1 + ((x + 1) >> 8)) >> 8
    x1   = X_W'(rl) + ROUND + X_W'(1);
    q    = (x1 + (x1 >> BYTE_W)) >> BYTE_W;
    mag  = {1'b0, kept[BYTE_W-2:0]} + pad;
    case (mode)
      MODE_RAW:    sum = (BYTE_W + 1)'($signed(code));
      MODE_LEVELS: sum = (BYTE_W + 1)'(lo) + $signed({1'b0, q[BYTE_W-1:0]});
      MODE_TWOS:   sum = (BYTE_W + 1)'($signed(kept)) + $signed({1'b0, pad});
      default:     sum = kept[BYTE_W-1] ? -$signed({1'b0, mag}) : $signed({1'b0, mag});
    endcase
    val = sum[BYTE_W-1:0];
  end

  logic unused;
  assign unused = &{1'b0, q[X_W-1:BYTE_W], sum[BYTE_W]};

endmodule : spa_deq
