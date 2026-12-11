// Module:     spa_planes
// Function:   Assembles one token's D stored bytes at a time for one side (keys or values)
//             from plane beats (planes 0 .. np-2 buffered in asp_ram_sdp, the last plane's
//             beat t completes token t) or D/32 raw beats, with its index, valid, planes,
//             raw flag and value scale; keeps the side's header beats (meta); passes the end
//             marker. The beats arrive through an input register; no header beat is
//             taken while meta_hold (walkthrough).
// Golden:     model/op_spa.py::assemble_tokens
// Latency:    2 cycles from the completing beat to t_valid (the input register, the
//             read); one beat per cycle, a token at most every 2 cycles
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_kind, in_idx, in_np, in_ntok;
//             t [stream]: t_valid, t_ready, t_code, t_tok, t_ok, t_last, t_raw, t_np,
//             t_sv, t_end;
//             state [level]: meta;
//             barrier [level]: meta_hold
// Parameters: D, T, BEAT_W
`include "mp_params.svh"
`include "params.svh"

module spa_planes #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned T = `T,  // tokens per page
    parameter int unsigned META_BEATS = 2 * D * 8 / `MP_BEAT_W,  // header beats kept (keys: lo, hi)
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned IDX_W = 7,  // bits of a beat index within a part
    parameter int unsigned TV_W = $clog2(`T + 1),  // bits of a valid-token count
    parameter int unsigned TOK_W = $clog2(`T),  // bits of a token index
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned BYTE_W_P = 8  // bits of a stored element
) (
    input logic clk,
    input logic rst_n,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic [           1:0] in_kind,
    input  logic [     IDX_W-1:0] in_idx,
    input  logic [      NP_W-1:0] in_np,
    input  logic [      TV_W-1:0] in_ntok,

    output logic                  t_valid,
    input  logic                  t_ready,
    output logic [D*BYTE_W_P-1:0] t_code,
    output logic [     TOK_W-1:0] t_tok,
    output logic                  t_ok,
    output logic                  t_last,
    output logic                  t_raw,
    output logic [      NP_W-1:0] t_np,
    output logic [      SV_W-1:0] t_sv,
    output logic                  t_end,

    output logic [META_BEATS*`MP_BEAT_W-1:0] meta,
    input  logic                             meta_hold  // no header beat taken while high
);

  localparam int unsigned BW = `MP_BEAT_W;  // bits of a beat
  localparam int unsigned PLANE_W = 2;  // bits of one plane of an element
  localparam int unsigned BYTE_W = 8;  // a stored element
  localparam int unsigned NBUF = 3;  // planes buffered (all but the last of four)
  localparam int unsigned RAW_BEATS = D * BYTE_W / BW;  // raw beats per token
  localparam int unsigned RB_W = $clog2(RAW_BEATS);  // bits of a raw beat index
  localparam logic [1:0] P_META = 2'd0, P_PLANE = 2'd1, P_RAW = 2'd2;  // parts (spa_route)

  localparam int unsigned IN_W = BW + 2 + IDX_W + NP_W + TV_W;  // a registered beat

  logic accept, load, hold, st_v_q, st_v_d, i_valid, i_ready, rst_ni, sp_ready;
  logic [BW-1:0] i_data;
  logic [1:0] i_kind;
  logic [IDX_W-1:0] i_idx;
  logic [NP_W-1:0] i_np;
  logic [TV_W-1:0] i_ntok;
  logic [D*BYTE_W-1:0] st_code_q, st_code_d;  // raw: the token's bytes; plane: the last beat
  logic [(RAW_BEATS-1)*BW-1:0] raw_q, raw_d;
  logic [META_BEATS*BW-1:0] meta_q, meta_d;
  logic [TOK_W-1:0] tok, st_tok_q, st_tok_d;
  logic [NP_W-1:0] j, st_np_q, st_np_d;
  logic [SV_W-1:0] st_sv_q, st_sv_d;
  logic st_ok_q, st_ok_d, st_raw_q, st_raw_d, st_end_q, st_end_d;
  logic [NBUF-1:0] we;
  logic [NBUF*BW-1:0] rd_data;

  asp_rst_bridge u_rst (  // registered reset of the vendored spill register (docs/library.md)
      .clk,
      .rst_n,
      .rst_ni
  );

  // the beat registered on the way in: in_ready is a flip-flop, and the decode below starts
  // from flip-flops (in the first link the route's FIFO head reached the plane RAMs' read
  // address through 9 levels of logic)
  spill_register #(
      .T     (logic [IN_W-1:0]),  // one beat and its part fields
      .Bypass(1'b0)
  ) u_in (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(in_valid),
      .ready_o(sp_ready),
      .data_i ({in_data, in_kind, in_idx, in_np, in_ntok}),
      .valid_o(i_valid),
      .ready_i(i_ready),
      .data_o ({i_data, i_kind, i_idx, i_np, i_ntok})
  );

  // the register leaves reset one cycle after rst_n (asp_rst_bridge): no beat is taken before
  assign in_ready = sp_ready && rst_ni;

  assign tok = (i_kind == P_RAW) ? TOK_W'(i_idx >> RB_W) : TOK_W'(i_idx);
  assign j = NP_W'(i_idx >> TOK_W);  // plane of a plane beat
  // the beat completes a token (the last plane read, the last raw beat) or is the end marker
  always_comb begin
    case (i_kind)
      P_META:  load = 1'b0;
      P_PLANE: load = (j == i_np - NP_W'(1));
      P_RAW:   load = (i_idx[RB_W-1:0] == RB_W'(RAW_BEATS - 1));
      default: load = 1'b1;
    endcase
  end
  // while a token is held: no token is loaded (a token every 2 cycles at most), the header
  // stays (the held token's page keeps its levels), and no plane is written at the held
  // token's address (the plane RAMs re-read it every cycle). t_ready reaches st_v_q alone.
  // meta_hold keeps the header for a token the consumer still works on (spa_dot's token
  // register reads the levels for D / LANES cycles after it took the token)
  assign hold    = (st_v_q && (load || i_kind == P_META || (i_kind == P_PLANE && tok == st_tok_q)))
                   || (i_kind == P_META && meta_hold);
  assign i_ready = !hold;
  assign accept = i_valid && i_ready;

  always_comb begin
    st_v_d = st_v_q && !t_ready;
    {st_code_d, st_tok_d, st_np_d, st_sv_d} = {st_code_q, st_tok_q, st_np_q, st_sv_q};
    {st_ok_d, st_raw_d, st_end_d} = {st_ok_q, st_raw_q, st_end_q};
    raw_d = raw_q;
    meta_d = meta_q;
    we = '0;
    if (accept) begin
      case (i_kind)
        P_META: begin
          for (int unsigned m = 0; m < META_BEATS; m++) begin
            if (i_idx == IDX_W'(m)) meta_d[m*BW+:BW] = i_data;
          end
        end
        P_PLANE: begin
          for (int unsigned b = 0; b < NBUF; b++) begin
            we[b] = (j == NP_W'(b)) && !load;
          end
          st_code_d = (D * BYTE_W)'(i_data);
        end
        P_RAW: begin
          for (int unsigned b = 0; b < RAW_BEATS - 1; b++) begin
            if (i_idx[RB_W-1:0] == RB_W'(b)) raw_d[b*BW+:BW] = i_data;
          end
          st_code_d = {i_data, raw_q};
        end
        default: ;  // the end marker
      endcase
      if (load) begin
        st_v_d   = 1'b1;
        st_tok_d = tok;
        st_np_d  = i_np;
        st_ok_d  = (TV_W'(tok) < i_ntok);
        st_raw_d = (i_kind == P_RAW);
        st_end_d = !(i_kind == P_RAW || i_kind == P_PLANE);
        for (int unsigned i = 0; i < T; i++) if (tok == TOK_W'(i)) st_sv_d = meta_q[i*SV_W+:SV_W];
      end else st_code_d = st_code_q;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st_v_q    <= 1'b0;
      st_code_q <= '0;
      st_tok_q  <= '0;
      st_np_q   <= '0;
      st_sv_q   <= '0;
      st_ok_q   <= 1'b0;
      st_raw_q  <= 1'b0;
      st_end_q  <= 1'b0;
      raw_q     <= '0;
      meta_q    <= '0;
    end else begin
      st_v_q    <= st_v_d;
      st_code_q <= st_code_d;
      st_tok_q  <= st_tok_d;
      st_np_q   <= st_np_d;
      st_sv_q   <= st_sv_d;
      st_ok_q   <= st_ok_d;
      st_raw_q  <= st_raw_d;
      st_end_q  <= st_end_d;
      raw_q     <= raw_d;
      meta_q    <= meta_d;
    end
  end

  for (genvar b = 0; b < NBUF; b++) begin : gen_buf
    asp_ram_sdp #(
        .AW(TOK_W),
        .DW(BW)
    ) u_plane (
        .clk,
        .wr_en  (we[b]),
        .wr_addr(tok),
        .wr_data(i_data),
        .rd_addr((accept && load) ? tok : st_tok_q),
        .rd_data(rd_data[b*BW+:BW])
    );
  end

  // a plane token's bytes: lane e takes 2 bits from each plane read, most significant
  // plane first; the last plane read is the stage's beat, unread planes are 0
  always_comb begin
    t_code = st_code_q;
    if (!st_raw_q) begin
      for (int unsigned e = 0; e < D; e++) begin
        for (int unsigned p = 0; p < NBUF; p++) begin
          t_code[e*BYTE_W+(BYTE_W-PLANE_W-PLANE_W*p)+:PLANE_W] =
              (NP_W'(p) + NP_W'(1) == st_np_q) ? st_code_q[e*PLANE_W+:PLANE_W]
              : (NP_W'(p) + NP_W'(1) < st_np_q) ? rd_data[p*BW+e*PLANE_W+:PLANE_W] : '0;
        end
        t_code[e*BYTE_W+:PLANE_W] = (st_np_q == NP_W'(NBUF + 1))
            ? st_code_q[e*PLANE_W+:PLANE_W] : '0;
      end
    end
  end

  assign t_valid = st_v_q;
  assign t_tok   = st_tok_q;
  assign t_ok    = st_ok_q && !st_end_q;
  assign t_last  = (st_tok_q == TOK_W'(T - 1)) && !st_end_q;
  assign t_raw   = st_raw_q;
  assign t_np    = st_np_q;
  assign t_sv    = st_sv_q;
  assign t_end   = st_end_q;
  assign meta    = meta_q;

endmodule : spa_planes
