// Module:     spa_dot
// Function:   Per key token, the base-2 logit of every query: the token's bytes, LANES at
//             a time, through level products (spa_rl), dequantizers (spa_deq) and G_MAX
//             MAC lane groups with adder trees, s_g = q_g . k', then y_g = floor(s_g
//             kappa_q / 2^(kf - 8)); nothing past the token register stalls: at most TAGS
//             tokens in flight, their logits buffered (walkthrough).
// Golden:     model/op_spa.py::token_logits
// Latency:    D / LANES cycles per token; from its last chunk: stages 1, A and B, MAC 3, tree
//             STAGES, logit 2, the buffer 1, the output register 1 cycle to y_valid
// Interfaces: k [stream]: k_valid, k_ready, k_code, k_tok, k_ok, k_last, k_raw, k_np;
//             frame [static]: lohi, levels, signmag, kappa, kf;
//             q [memory]: q_addr -> q_data (spa_qbuf, read the cycle before stage B);
//             y [stream]: y_valid, y_ready, y_y, y_tok, y_ok, y_last;
//             state [level]: busy (a token in the token register: lohi is read)
// Parameters: D, T, G_MAX, LANES, Y_W, KF_MIN
`include "params.svh"

module spa_dot #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned LANES = `LANES,  // channels per cycle
    parameter int unsigned Y_W = `Y_W,  // bits of a logit
    parameter int LSH_MAX = 8 - `KF_MIN,  // largest left shift (kf >= KF_MIN)
    parameter int unsigned TOK_W = $clog2(`T),  // bits of a token index
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned BYTE_W = 8,  // an element
    parameter int unsigned N_W = 16  // bits of kappa_q
) (
    input logic clk,
    input logic rst_n,
    input logic k_valid,
    output logic k_ready,
    input logic [D*BYTE_W-1:0] k_code,
    input logic [TOK_W-1:0] k_tok,
    input logic k_ok,
    input logic k_last,
    input logic k_raw,
    input logic [NP_W-1:0] k_np,
    input logic [2*D*BYTE_W-1:0] lohi,  // the page's lo (D bytes) then hi (D bytes)
    input logic levels,
    input logic signmag,
    output logic [$clog2(D/LANES)-1:0] q_addr,  // the queries' chunk wanted next
    input logic [G_MAX*LANES*BYTE_W-1:0] q_data,  // the chunk asked one cycle ago
    input logic [N_W-1:0] kappa,
    input logic signed [BYTE_W-1:0] kf,
    output logic y_valid,
    input logic y_ready,
    output logic [G_MAX*Y_W-1:0] y_y,
    output logic [TOK_W-1:0] y_tok,
    output logic y_ok,
    output logic y_last,
    output logic busy  // a token in the token register (it reads lohi)
);

  localparam int unsigned CH = D / LANES;  // chunks per token
  localparam int unsigned CH_W = $clog2(CH + 1);  // bits of a chunk index
  localparam int unsigned CA_W = $clog2(CH);  // bits of a chunk address
  localparam int unsigned ACC_W = 2 * BYTE_W + CH_W + 1;  // one lane's sum over chunks
  localparam int unsigned S_W = ACC_W + $clog2(LANES);  // a token score's bits
  localparam int unsigned P_W = S_W + N_W + 1;  // s kappa_q
  localparam int unsigned TAG_W = TOK_W + 2;  // index, valid, last
  localparam int unsigned FY = 8;  // fractional bits of y (spa_core.FY)
  localparam int unsigned RL_W = 2 * BYTE_W;  // a level product (spa_rl)
  localparam int unsigned S1_W = 3 * LANES * BYTE_W + NP_W + 3;  // stage 1's data
  localparam int unsigned A_W = LANES * (2 * BYTE_W + RL_W) + NP_W + 2;  // stage A's data
  // tokens past the token register at most: the logit buffer's depth, so the stages after
  // the token register never wait (the latency of a token is about 16 cycles: 16 covers
  // D / LANES = 2 as well as 4)
  localparam int unsigned TAGS = 16;
  localparam logic [NP_W-1:0] NP_FULL = NP_W'(4);  // raw tokens: all four planes
  localparam int SH_MAX = 63;  // a right shift this long gives the sign (signed, as sh: S13)
  localparam int unsigned SH_W = 6;  // bits of a shift amount (SH_MAX, LSH_MAX)
  localparam logic [1:0] M_RAW = 2'd0, M_LEVELS = 2'd1, M_TWOS = 2'd2, M_SIGNMAG = 2'(3);

  logic tv_q, tv_d, raw_q, raw_d, last_chunk, push_ready, pop_valid, o_push_ready, o_valid;
  logic o_take, r_ready, rst_ni;
  logic [G_MAX*Y_W-1:0] o_y;
  logic s1_v_q, s1_v_d, s1_raw, a_v_q, a_v_d, b_v_q, b_v_d, v1_q, v1_d, v2_q, v2_d;
  logic [D*BYTE_W-1:0] code_q, code_d;
  logic [NP_W-1:0] np_q, np_d, s1_np, a_np;
  logic [CH_W-1:0] c_q, c_d, c_next, s1_c_q, s1_c_d, a_c_q, a_c_d, b_c_q, b_c_d;
  logic [LANES*BYTE_W-1:0]
      kv, code_c, lo_c, hi_c, s1_code, s1_lo, s1_hi, a_code, a_lo, b_k_q, b_k_d;
  logic [LANES*RL_W-1:0] rl_c, a_rl;
  logic [S1_W-1:0] s1_q, s1_d;  // stage 1: the chunk's bytes, lo, hi, planes, raw, mode
  logic [A_W-1:0] a_q, a_d;  // stage A: the chunk's bytes, lo, level products, index, planes, mode
  logic [1:0] mode, s1_mode, a_mode;
  logic [G_MAX-1:0] mrdy, mval, trdy, tval;
  logic [G_MAX*LANES*ACC_W-1:0] lanes;
  logic [G_MAX*S_W-1:0] s;
  logic [G_MAX*P_W-1:0] p1_q, p1_d;
  logic [G_MAX*Y_W-1:0] y2_q, y2_d;
  // the frame's kappa_q and shift, registered (static while a frame's tokens are in flight;
  // in the link opspa6 the back frame's kappa / kf reached y2_q through 10 levels)
  logic [N_W-1:0] kq_q, kq_d;
  logic right_q, right_d;  // kf >= FY: a right shift
  logic [SH_W-1:0] rsh_q, rsh_d, lsh_q, lsh_d;  // the right shift, the left shift
  logic [TAG_W-1:0] tag;
  logic [$clog2(TAGS+1)-1:0] tag_count, o_count;
  int sh;

  assign mode = raw_q ? M_RAW : levels ? M_LEVELS : signmag ? M_SIGNMAG : M_TWOS;
  // the chunk c_q of the token and of the page's levels (a constant slice per chunk)
  always_comb begin
    {code_c, lo_c, hi_c} = '0;
    for (int unsigned ch = 0; ch < CH; ch++) begin
      if (c_q == CH_W'(ch)) begin
        code_c = code_q[ch*LANES*BYTE_W+:LANES*BYTE_W];
        lo_c   = lohi[ch*LANES*BYTE_W+:LANES*BYTE_W];
        hi_c   = lohi[(D+ch*LANES)*BYTE_W+:LANES*BYTE_W];
      end
    end
  end
  for (genvar l = 0; l < LANES; l++) begin : gen_rl
    spa_rl u_rl (
        .code(s1_code[l*BYTE_W+:BYTE_W]),
        .np  (s1_np),
        .lo  (s1_lo[l*BYTE_W+:BYTE_W]),
        .hi  (s1_hi[l*BYTE_W+:BYTE_W]),
        .rl  (rl_c[l*RL_W+:RL_W])
    );
  end
  for (genvar l = 0; l < LANES; l++) begin : gen_deq
    spa_deq u_deq (
        .code(a_code[l*BYTE_W+:BYTE_W]),
        .np  (a_np),
        .mode(a_mode),
        .lo  (a_lo[l*BYTE_W+:BYTE_W]),
        .rl  (a_rl[l*RL_W+:RL_W]),
        .val (kv[l*BYTE_W+:BYTE_W])
    );
  end

  // the token register: one chunk a cycle (nothing after it waits); a token is taken with
  // its last chunk or into an empty register, while its tag has room (TAGS in flight)
  assign last_chunk = (c_q == CH_W'(CH - 1));
  assign c_next = last_chunk ? '0 : c_q + CH_W'(1);
  assign k_ready = (!tv_q || last_chunk) && push_ready;
  always_comb begin
    {tv_d, code_d, raw_d, np_d, c_d} = {tv_q, code_q, raw_q, np_q, c_q};
    if (tv_q) {c_d, tv_d} = {c_next, !last_chunk};
    if (k_valid && k_ready)
      {tv_d, code_d, raw_d, np_d, c_d} = {1'b1, k_code, k_raw, k_np, CH_W'(0)};
  end

  // stage 1 (the selected chunk of the token and of the page's levels), stage A (its level
  // products, registered before the dequantizers) and stage B (one chunk of dequantized
  // keys): registers loaded every cycle, no enable (the spill registers here had enables of
  // 2,055 and 1,282 loads in an earlier link; the chunk select and spa_rl in one cycle
  // were its deepest paths, 11 to 13 levels)
  assign {s1_v_d, s1_c_d} = {tv_q, c_q};
  assign s1_d = {code_c, lo_c, hi_c, np_q, raw_q, mode};
  assign {s1_code, s1_lo, s1_hi, s1_np, s1_raw, s1_mode} = s1_q;
  assign a_v_d = s1_v_q;
  assign a_d = {s1_code, s1_lo, rl_c, s1_raw ? NP_FULL : s1_np, s1_mode};
  assign a_c_d = s1_c_q;
  assign {a_code, a_lo, a_rl, a_np, a_mode} = a_q;
  assign {b_v_d, b_k_d, b_c_d} = {a_v_q, kv, a_c_q};
  // the queries' chunk of stage A's beat, read now: q_data holds it when the beat is in B
  // (q_addr from flip-flops; c_q is 0 whenever tv_q is low, so an idle unit asks chunk 0
  // two cycles later)
  assign q_addr = CA_W'(a_c_q);

  for (genvar g = 0; g < G_MAX; g++) begin : gen_q
    // products on DSP blocks, the operands registered in the DSP (its A and B registers:
    // no path from stage B or spa_qbuf through the multiplier; that link's request R1)
    // and the product before the add (its M register)
    asp_mac_lanes #(
        .N(LANES),
        .AW(BYTE_W),
        .BW(BYTE_W),
        .ACC_W(ACC_W),
        .DSP(1'b1),
        .PIPE(2)
    ) u_mac (
        .clk,
        .rst_n,
        .in_valid(b_v_q),
        .in_ready(mrdy[g]),
        .in_a(b_k_q),
        .in_b(q_data[g*LANES*BYTE_W+:LANES*BYTE_W]),
        .in_first(b_c_q == '0),
        .in_last(b_c_q == CH_W'(CH - 1)),
        .out_valid(mval[g]),
        .out_ready(1'b1),
        .out_acc(lanes[g*LANES*ACC_W+:LANES*ACC_W])
    );
    asp_adder_tree #(
        .N(LANES),
        .W(ACC_W)
    ) u_tree (
        .clk,
        .rst_n,
        .in_valid (mval[0]),
        .in_ready (trdy[g]),
        .in_data  (lanes[g*LANES*ACC_W+:LANES*ACC_W]),
        .out_valid(tval[g]),
        .out_ready(1'b1),
        .out_sum  (s[g*S_W+:S_W])
    );
  end

  // logit: p = s kappa_q, then the shift (two registered stages, no enable)
  always_comb begin
    v1_d = tval[0];
    v2_d = v1_q;
    sh = int'(kf) - FY;
    kq_d = kappa;
    right_d = (sh >= 0);
    rsh_d = (sh < 0) ? '0 : SH_W'((sh > SH_MAX) ? SH_MAX : sh);
    lsh_d = (sh >= 0) ? '0 : SH_W'((-sh > LSH_MAX) ? LSH_MAX : -sh);
    for (int unsigned g = 0; g < G_MAX; g++) begin
      p1_d[g*P_W+:P_W] = P_W'($signed(s[g*S_W+:S_W]) * $signed({1'b0, kq_q}));
      y2_d[g*Y_W+:Y_W] = right_q ? Y_W'($signed(p1_q[g*P_W+:P_W]) >>> rsh_q) :
          Y_W'($signed(p1_q[g*P_W+:P_W])) <<< lsh_q;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      tv_q    <= 1'b0;
      c_q     <= '0;
      s1_v_q  <= 1'b0;
      s1_c_q  <= '0;
      a_v_q   <= 1'b0;
      a_c_q   <= '0;
      b_v_q   <= 1'b0;
      v1_q    <= 1'b0;
      v2_q    <= 1'b0;
      kq_q    <= '0;
      right_q <= 1'b0;
      rsh_q   <= '0;
      lsh_q   <= '0;
    end else begin
      tv_q    <= tv_d;
      c_q     <= c_d;
      s1_v_q  <= s1_v_d;
      s1_c_q  <= s1_c_d;
      a_v_q   <= a_v_d;
      a_c_q   <= a_c_d;
      b_v_q   <= b_v_d;
      v1_q    <= v1_d;
      v2_q    <= v2_d;
      kq_q    <= kq_d;
      right_q <= right_d;
      rsh_q   <= rsh_d;
      lsh_q   <= lsh_d;
    end
  end
  always_ff @(posedge clk) begin  // the data: no reset (each word is read only under its valid)
    raw_q  <= raw_d;
    np_q   <= np_d;
    code_q <= code_d;
    s1_q   <= s1_d;
    a_q    <= a_d;
    b_k_q  <= b_k_d;
    b_c_q  <= b_c_d;
    p1_q   <= p1_d;
    y2_q   <= y2_d;
  end

  // the tags (index, valid, last) of the tokens in flight, and their logits: a tag is taken
  // with the token and given back with its logit, so the logit buffer is never full
  asp_fifo #(
      .WIDTH(TAG_W),
      .DEPTH(TAGS)
  ) u_tags (
      .clk,
      .rst_n,
      .push_valid(k_valid && k_ready),
      .push_ready,
      .push_data({k_tok, k_ok, k_last}),
      .pop_valid,
      .pop_ready(o_take),
      .pop_data(tag),
      .count(tag_count)
  );
  asp_fifo #(
      .WIDTH(G_MAX * Y_W),
      .DEPTH(TAGS)
  ) u_ybuf (
      .clk,
      .rst_n,
      .push_valid(v2_q),
      .push_ready(o_push_ready),
      .push_data(y2_q),
      .pop_valid(o_valid),
      .pop_ready(r_ready),
      .pop_data(o_y),
      .count(o_count)
  );

  // the logit and its tag registered on the way out: the softmax starts from flip-flops
  // (from the buffer's distributed RAM its entry maximum missed by 26 ps in the fit
  // 9efe52); a token in this register holds no tag, so at most TAGS + 2 are in flight
  assign o_take = o_valid && r_ready;
  asp_rst_bridge u_rst (  // registered reset of the vendored spill register (docs/library.md)
      .clk,
      .rst_n,
      .rst_ni
  );
  spill_register #(
      .T     (logic [G_MAX*Y_W+TAG_W-1:0]),  // the logits and the tag
      .Bypass(1'b0)
  ) u_yreg (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(o_valid),
      .ready_o(r_ready),
      .data_i ({o_y, tag}),
      .valid_o(y_valid),
      .ready_i(y_ready),
      .data_o ({y_y, y_tok, y_ok, y_last})
  );
  assign busy = tv_q;

  logic unused;
  assign unused = &{1'b0, mrdy, mval, trdy, tval, pop_valid, tag_count, o_count, o_push_ready};

  // the lane counts simulated bit-exact (contract section 4, 2026-11-24): others stop here;
  // a token is at least two chunks (the chunk address has a bit: D = 64 takes LANES = 32)
  localparam int unsigned LANES_A = 32, LANES_B = 64;  // the legal LANES
  if (!(LANES == LANES_A || LANES == LANES_B) || D / LANES < 2) begin : gen_lanes
    $error("spa_dot: LANES is 32 or 64 and at most D / 2 (contract section 4)");
  end

endmodule : spa_dot
