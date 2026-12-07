// Module:     asp_silu
// Function:   SiLU x * sigmoid(x) of one Q12 input a cycle over the whole 21-bit range,
//             output Q12 in 21 bits (no saturation): the sigmoid a 256-segment
//             piecewise-linear Q15 table over [-16, 16) (asp_rom), as the vendored
//             fx_silu, with knots up to 1.0 exactly instead of capped below it.
// Golden:     model/asp_silu.py::silu_w
// Latency:    5 cycles from an accepted input to its output; one input per cycle when
//             the output is not stalled
// Interfaces: in [stream]: in_valid, in_ready, in_x (Q12, signed);
//             out [stream]: out_valid, out_ready, out_y (Q12, signed)
// Parameters: none
//
// Stages: 1 the segment index and fraction of the clamped argument (the table word read
// in step, by asp_rom); 2 the interpolation product (b - a) * frac; 3 the sigmoid,
// a + the product shifted down 9 with rounding; 4 x * sigmoid; 5 that product shifted down
// 15, rounding half away from zero. The pipeline stalls whole while the output is held.
// The table is TABLE below, written by model/asp_silu.py::table_literal and compared
// with it by model/test_asp_silu.py. The gate product silu(g) * u is the datapath's.

module asp_silu #(
    localparam int unsigned X_W = 21,  // input and output bits (Q12, signed)
    localparam int unsigned X_F = 12,  // fraction bits of x and y
    localparam int unsigned EDGE = 16,  // the table spans [-EDGE, EDGE)
    localparam int unsigned STAGES = 5,  // registers from input to output
    localparam int unsigned KNOT_W = 17,  // a knot: Q15 sigmoid, 0 .. 32768
    localparam int unsigned IDX_W = 8,  // segment index: 256 segments of 1/8
    localparam int unsigned FRAC_W = 9,  // position inside a segment (Q12 bits below it)
    localparam int unsigned SIG_F = 15,  // fraction bits of the sigmoid
    localparam int unsigned U_W = IDX_W + FRAC_W,  // clamped argument + 16, unsigned
    localparam int unsigned T_W = KNOT_W + FRAC_W,  // (b - a) * frac + half
    localparam int unsigned M_W = X_W + KNOT_W + 1,  // x * sigmoid (signed)
    localparam logic signed [X_W-1:0] X_HI = X_W'((EDGE << X_F) - 1),  // table top, Q12
    localparam logic signed [X_W-1:0] X_LO = -X_W'(EDGE << X_F),  // table bottom, Q12
    // segment k's knots: a in bits [k*34 +: 17], b in [k*34 + 17 +: 17]
    localparam logic [(2**IDX_W)*2*KNOT_W-1:0] TABLE = {
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100008000,
      34'h100007fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7fff,
      34'h0fffe7ffe,
      34'h0fffc7ffe,
      34'h0fffc7ffe,
      34'h0fffc7ffe,
      34'h0fffc7ffd,
      34'h0fffa7ffd,
      34'h0fffa7ffc,
      34'h0fff87ffc,
      34'h0fff87ffb,
      34'h0fff67ffb,
      34'h0fff67ffa,
      34'h0fff47ff9,
      34'h0fff27ff8,
      34'h0fff07ff7,
      34'h0ffee7ff6,
      34'h0ffec7ff5,
      34'h0ffea7ff4,
      34'h0ffe87ff2,
      34'h0ffe47ff0,
      34'h0ffe07fee,
      34'h0ffdc7feb,
      34'h0ffd67fe9,
      34'h0ffd27fe6,
      34'h0ffcc7fe2,
      34'h0ffc47fde,
      34'h0ffbc7fda,
      34'h0ffb47fd5,
      34'h0ffaa7fcf,
      34'h0ff9e7fc8,
      34'h0ff907fc1,
      34'h0ff827fb8,
      34'h0ff707faf,
      34'h0ff5e7fa4,
      34'h0ff487f98,
      34'h0ff307f8a,
      34'h0ff147f7b,
      34'h0fef67f69,
      34'h0fed27f55,
      34'h0feaa7f3e,
      34'h0fe7c7f25,
      34'h0fe4a7f08,
      34'h0fe107ee7,
      34'h0fdce7ec2,
      34'h0fd847e98,
      34'h0fd307e69,
      34'h0fcd27e33,
      34'h0fc667df7,
      34'h0fbee7db3,
      34'h0fb667d66,
      34'h0facc7d0f,
      34'h0fa1e7cad,
      34'h0f95a7c3f,
      34'h0f87e7bc4,
      34'h0f7887b39,
      34'h0f6727a9d,
      34'h0f53a79ee,
      34'h0f3dc792a,
      34'h0f254784f,
      34'h0f09e775b,
      34'h0eeb6764a,
      34'h0ec94751b,
      34'h0ea3673cc,
      34'h0e7987258,
      34'h0e4b070be,
      34'h0e17c6efb,
      34'h0ddf66d0d,
      34'h0da1a6af1,
      34'h0d5e268a6,
      34'h0d14c662b,
      34'h0cc56637f,
      34'h0c6fe60a1,
      34'h0c1425d93,
      34'h0bb265a57,
      34'h0b4ae56ef,
      34'h0adde5360,
      34'h0a6c04fad,
      34'h09f5a4bdc,
      34'h097b847f5,
      34'h08fea43ff,
      34'h087fe4000,
      34'h080003c01,
      34'h07802380b,
      34'h070163424,
      34'h068483053,
      34'h060a62ca0,
      34'h059402911,
      34'h0522225a9,
      34'h04b52226d,
      34'h044da1f5f,
      34'h03ebe1c81,
      34'h0390219d5,
      34'h033aa175a,
      34'h02eb4150f,
      34'h02a1e12f3,
      34'h025e61105,
      34'h0220a0f42,
      34'h01e840da8,
      34'h01b500c34,
      34'h018680ae5,
      34'h015ca09b6,
      34'h0136c08a5,
      34'h0114a07b1,
      34'h00f6206d6,
      34'h00dac0612,
      34'h00c240563,
      34'h00ac604c7,
      34'h0098e043c,
      34'h0087803c1,
      34'h007820353,
      34'h006a602f1,
      34'h005e2029a,
      34'h00534024d,
      34'h0049a0209,
      34'h0041201cd,
      34'h0039a0197,
      34'h0032e0168,
      34'h002d0013e,
      34'h0027c0119,
      34'h0023200f8,
      34'h001f000db,
      34'h001b600c2,
      34'h0018400ab,
      34'h001560097,
      34'h0012e0085,
      34'h0010a0076,
      34'h000ec0068,
      34'h000d0005c,
      34'h000b80051,
      34'h000a20048,
      34'h00090003f,
      34'h0007e0038,
      34'h000700031,
      34'h00062002b,
      34'h000560026,
      34'h0004c0022,
      34'h00044001e,
      34'h0003c001a,
      34'h000340017,
      34'h0002e0015,
      34'h0002a0012,
      34'h000240010,
      34'h00020000e,
      34'h0001c000c,
      34'h00018000b,
      34'h00016000a,
      34'h000140009,
      34'h000120008,
      34'h000100007,
      34'h0000e0006,
      34'h0000c0005,
      34'h0000a0005,
      34'h0000a0004,
      34'h000080004,
      34'h000080003,
      34'h000060003,
      34'h000060002,
      34'h000040002,
      34'h000040002,
      34'h000040002,
      34'h000040001,
      34'h000020001,
      34'h000020001,
      34'h000020001,
      34'h000020001,
      34'h000020001,
      34'h000020001,
      34'h000020001,
      34'h000020001,
      34'h000020000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000,
      34'h000000000
    }
) (
    input logic clk,
    input logic rst_n,

    input  logic           in_valid,
    output logic           in_ready,
    input  logic [X_W-1:0] in_x,

    output logic           out_valid,
    input  logic           out_ready,
    output logic [X_W-1:0] out_y
);

  logic adv;  // every stage moves: the output register is empty or being read
  assign adv      = !out_valid || out_ready;
  assign in_ready = adv;

  // stage 1: clamp into the table, split into segment index and fraction
  logic signed [X_W-1:0] xs, xc;
  logic [U_W-1:0] u;
  logic [IDX_W-1:0] idx1_d, idx1_q, rd_addr;
  logic [FRAC_W-1:0] frac1_d, frac1_q;
  logic [X_W-1:0] x1_d, x1_q;
  assign xs = $signed(in_x);
  assign xc = (xs > X_HI) ? X_HI : ((xs < X_LO) ? X_LO : xs);
  assign u = U_W'(xc - X_LO);
  assign idx1_d = u[U_W-1:FRAC_W];
  assign frac1_d = u[FRAC_W-1:0];
  assign x1_d = in_x;
  // the table register follows idx1_q: while stalled it re-reads the held index
  assign rd_addr = adv ? idx1_d : idx1_q;

  logic [2*KNOT_W-1:0] word1;  // the knots of stage 1's segment
  asp_rom #(
      .AW  (IDX_W),
      .DW  (2 * KNOT_W),
      .INIT(TABLE)
  ) u_table (
      .clk    (clk),
      .rd_addr(rd_addr),
      .rd_data(word1)
  );

  // stage 2: the interpolation product, with the rounding half (b >= a: knots ascend)
  logic [KNOT_W-1:0] a2_d, a2_q, b1;
  logic [T_W-1:0] t2_d, t2_q;
  logic [X_W-1:0] x2_q;
  assign a2_d = word1[KNOT_W-1:0];
  assign b1   = word1[2*KNOT_W-1:KNOT_W];
  assign t2_d = (T_W'(b1) - T_W'(a2_d)) * T_W'(frac1_q) + T_W'(1 << (FRAC_W - 1));

  // stage 3: the sigmoid, Q15 in [0, 1]
  logic [KNOT_W-1:0] sig3_d, sig3_q;
  logic [X_W-1:0] x3_q;
  assign sig3_d = a2_q + KNOT_W'(t2_q >> FRAC_W);

  // stage 4: x * sigmoid
  logic signed [M_W-1:0] m4_d, m4_q;
  assign m4_d = M_W'($signed(x3_q)) * M_W'($signed({1'b0, sig3_q}));

  // stage 5: down 15 bits, half away from zero (|y| <= |x|: no clip)
  logic signed [M_W-1:0] mag, rnd;
  logic [X_W-1:0] y5_d, y5_q;
  assign mag  = m4_q[M_W-1] ? -m4_q : m4_q;
  assign rnd  = (mag + M_W'(1 << (SIG_F - 1))) >>> SIG_F;
  assign y5_d = m4_q[M_W-1] ? X_W'(-rnd) : X_W'(rnd);

  logic [STAGES-1:0] v_d, v_q;  // stage k holds an input in flight
  assign v_d = adv ? {v_q[STAGES-2:0], in_valid} : v_q;

  always_ff @(posedge clk) begin
    if (!rst_n) v_q <= '0;
    else v_q <= v_d;
  end

  always_ff @(posedge clk) begin
    if (adv) begin
      idx1_q <= idx1_d;
      frac1_q <= frac1_d;
      x1_q <= x1_d;
      a2_q <= a2_d;
      t2_q <= t2_d;
      x2_q <= x1_q;
      sig3_q <= sig3_d;
      x3_q <= x2_q;
      m4_q <= m4_d;
      y5_q <= y5_d;
    end
  end

  assign out_valid = v_q[STAGES-1];
  assign out_y     = y5_q;

endmodule
