// Module:     op_spa
// Function:   The clustered, precision-scaled page-attention engine in the operator slot:
//             per input frame (a 64-byte descriptor and g int8 queries) spa_frame's
//             attend_frame over the resident KV image (operand 1), returned as 33 g output
//             beats (17 g at D = 64); cfg_user[0] (DENSE): every frame in the dense mode.
//             FLIGHT = 2: the next frame's load, centroids and selection overlap this
//             frame's fetches.
// Golden:     model/op_spa.py::golden
// Latency:    per frame: its input beats, R1 (n_cand x D / 32 beats at the port's pace),
//             the selection, R2 (the fetched beats, or D / LANES cycles per key token and
//             D / VLANES per value token when slower), 33 g output beats (17 g at D = 64)
// Interfaces: call [req/resp]: start, done, cfg_user, cfg_frames, cfg_opnd_base,
//             cfg_opnd_bytes (cfg_opnd_base[1]: the KV image);
//             in [stream]: in_valid, in_ready, in_data, in_last;
//             req [stream]: req_valid, req_ready, req_addr, req_beats, req_tag;
//             rsp [stream]: rsp_valid, rsp_ready, rsp_data, rsp_tag, rsp_last;
//             out [stream]: out_valid, out_ready, out_data, out_last
// Parameters: D, T, G_MAX, SCORE_W, Y_W, EXP_W, VLANES, ACC_W, ADDR_W, BEATS_W, TAG_W, BEAT_W, OUT_W, CFG_W, FRAMES_W, N_OPND,
//             OPND_BYTES_W, LANES, VBUF, N_CAND_MAX, FLIGHT, CENT_CHUNK, CENT_EVERY
`include "mp_params.svh"
`include "op_params.svh"
`include "params.svh"

module op_spa (
    input logic clk,
    input logic rst_n,

    input  logic                                   start,
    output logic                                   done,
    input  logic [                  `MP_CFG_W-1:0] cfg_user,
    input  logic [               `OP_FRAMES_W-1:0] cfg_frames,
    input  logic [      `OP_N_OPND*`MP_ADDR_W-1:0] cfg_opnd_base,
    input  logic [`OP_N_OPND*`OP_OPND_BYTES_W-1:0] cfg_opnd_bytes,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,
    input  logic                   rsp_valid,
    output logic                   rsp_ready,
    input  logic [ `MP_BEAT_W-1:0] rsp_data,
    input  logic [  `MP_TAG_W-1:0] rsp_tag,
    input  logic                   rsp_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  localparam int unsigned BYTE_W = 8;  // an element
  localparam int unsigned N_W = 16;  // a descriptor count
  localparam int unsigned NP_W = 3;  // a planes count
  localparam int unsigned TIERS = 4;  // tier entries of a descriptor
  localparam int unsigned QS_W = 8 + $clog2(`G_MAX + 1);  // a q_sum channel
  localparam int unsigned TOK_W = $clog2(`T);  // a token index
  localparam int unsigned TV_W = $clog2(`T + 1);  // a valid-token count
  localparam int unsigned IDX_W = 7;  // a beat index within a part
  localparam int unsigned LEN_W = N_W + 2;  // a fetch's beats
  localparam int unsigned E_W = `EXP_W + 1;  // a weight
  localparam int unsigned UP_W = 6;  // a rescale shift
  localparam int unsigned K_META = 2 * `D * BYTE_W / `MP_BEAT_W;  // key header beats kept (lo, hi)
  localparam int unsigned N_BASES = 6, WORD_W = 32;  // the descriptor's region bases
  localparam int unsigned SV_W = 16;  // a value scale

  localparam int unsigned CNT_W = $clog2(`N_CAND_MAX + 1);  // a ranked count
  localparam int unsigned Q_SLOT_W = $clog2(`G_MAX * `D * BYTE_W / `MP_BEAT_W);  // a query beat

  // the front frame (spa_front's register: its load, R1, the selection)
  logic f_start, f_held, f_free, f_dense, f_sink, f_levels, f_signmag, f_ranked;
  logic [N_BASES*WORD_W-1:0] f_base;
  logic [N_W-1:0] f_pf, f_nc, f_nt, f_kq;
  logic signed [BYTE_W-1:0] f_kf;
  logic [$clog2(`G_MAX+1)-1:0] f_g;
  logic [TIERS*NP_W-1:0] f_npk, f_npv;
  logic [TIERS*N_W-1:0] f_tn;
  logic [`G_MAX-1:0] f_qen;
  logic qw_valid, load_ok, idle, fpar, kpar, s1_done, c_busy;
  logic [  Q_SLOT_W-1:0] qw_slot;
  logic [`MP_BEAT_W-1:0] qw_data;
  // the back frame (spa_frames' register: its fetches, the two sides, the output)
  logic k_start, k_done, k_thr, cent_wait, k_dense, k_sink, k_levels, k_signmag, k_ranked;
  logic [N_BASES*WORD_W-1:0] k_base;
  logic [N_W-1:0] k_pf, k_nc, k_nt, k_kq;
  logic signed [BYTE_W-1:0] k_kf;
  logic [$clog2(`G_MAX+1)-1:0] k_g;
  logic [TIERS*NP_W-1:0] k_npk, k_npv;
  logic [`G_MAX-1:0] k_qen;
  logic [$clog2(`D/`LANES)-1:0] q_addr;  // spa_dot reads the queries' chunks from spa_qbuf
  logic [`G_MAX*`LANES*BYTE_W-1:0] q_data;
  logic [`D*QS_W-1:0] q_sum;
  // R1 and the selection
  logic s_valid, s_ready, p_valid, p_ready, p_end;
  logic [`SCORE_W-1:0] s_score;
  logic [TIERS*2-1:0] t_mode;
  logic [TIERS*`SCORE_W-1:0] t_thr;
  logic [TIERS*CNT_W-1:0] t_take;
  logic [$clog2(`N_CAND_MAX)-1:0] r_addr;
  logic [`SCORE_W-1:0] r_data;
  // the two fetch command sources
  logic pc_valid, pc_ready, cc_valid, cc_ready;
  logic [2:0] pc_kind;
  logic [`MP_ADDR_W-1:0] pc_addr, cc_addr;
  logic [LEN_W-1:0] pc_beats, cc_beats;
  logic [NP_W-1:0] pc_np;
  logic [TV_W-1:0] pc_ntok;
  logic [N_W:0] p_page;
  logic [NP_W-1:0] p_npk, p_npv;
  // the cutter's request, before the port's register
  logic rq_valid, rq_ready, rq_room, rst_ni;
  logic [ `MP_ADDR_W-1:0] rq_addr;
  logic [`MP_BEATS_W-1:0] rq_beats;
  // fetches and responses; ks_, vs_: the two sides' beats after spa_psplit (one token a
  // plane beat; at D = 128 the same as k_, vb_)
  logic sg_valid, sg_ready, cpl, c_valid, c_ready, k_valid, k_ready, v_valid, v_ready;
  logic [2:0] sg_kind;
  logic [LEN_W-1:0] sg_beats;
  logic [NP_W-1:0] sg_np, k_np, v_np, ks_np, vs_np;
  logic [TV_W-1:0] sg_ntok, k_ntok, v_ntok, ks_ntok, vs_ntok;
  logic [`MP_BEAT_W-1:0] c_data, k_data, v_data, ks_data, vs_data;
  logic [1:0] k_kind, v_kind, ks_kind, vs_kind;
  logic [IDX_W-1:0] k_idx, v_idx, ks_idx, vs_idx;
  // the value side's beats after the buffer (VBUF)
  logic vb_valid, vb_ready, k_busy, ks_valid, ks_ready, vs_valid, vs_ready;
  logic [`MP_BEAT_W-1:0] vb_data;
  logic [1:0] vb_kind;
  logic [IDX_W-1:0] vb_idx;
  logic [NP_W-1:0] vb_np;
  logic [TV_W-1:0] vb_ntok;
  // the key side
  logic kt_valid, kt_ready, kt_ok, kt_last, kt_raw, kt_end;
  logic [`D*BYTE_W-1:0] kt_code;
  logic [TOK_W-1:0] kt_tok;
  logic [NP_W-1:0] kt_np;
  logic [SV_W-1:0] kt_sv;
  logic [K_META*`MP_BEAT_W-1:0] k_meta;
  logic y_valid, y_ready, y_ok, y_last;
  logic [`G_MAX*`Y_W-1:0] y_y;
  logic [TOK_W-1:0] y_tok;
  // the value side
  logic vt_valid, vt_ready, vt_ok, vt_last, vt_raw, vt_end;
  logic [`D*BYTE_W-1:0] vt_code, w_code;
  logic [TOK_W-1:0] vt_tok;
  logic [NP_W-1:0] vt_np, w_np;
  logic [SV_W-1:0] vt_sv, w_sv;
  logic [`MP_BEAT_W-1:0] v_meta;
  logic w_valid, w_ready, w_raw, w_resc, w_end, r_valid, r_ready, r_qlast, r_last;
  logic [`G_MAX*E_W-1:0] w_e;
  logic [`G_MAX*UP_W-1:0] w_up;
  logic [`VLANES*`ACC_W-1:0] r_row;
  logic [`ACC_W-1:0] r_den;

  spa_front u_front (
      .clk,
      .rst_n,
      .start,
      .done,
      .cfg_frames,
      .cfg_user,
      .cfg_img_bytes(cfg_opnd_bytes[`OP_OPND_BYTES_W+:`OP_OPND_BYTES_W]),
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .job_start(f_start),
      .job_held(f_held),
      .job_free(f_free),
      .load_ok,
      .idle,
      .job_base(f_base),
      .job_page_first(f_pf),
      .job_n_cand(f_nc),
      .job_n_tail(f_nt),
      .job_kappa(f_kq),
      .job_kf(f_kf),
      .job_g(f_g),
      .job_dense(f_dense),
      .job_sink(f_sink),
      .job_levels(f_levels),
      .job_signmag(f_signmag),
      .job_ranked(f_ranked),
      .job_np_k(f_npk),
      .job_np_v(f_npv),
      .job_tier_n(f_tn),
      .job_qen(f_qen),
      .q_valid(qw_valid),
      .q_slot(qw_slot),
      .q_data(qw_data)
  );

  // the fields the back stage reads, carried from the front register to the back one
  localparam int unsigned FR_W = $bits(
      {
        f_base,
        f_pf,
        f_nc,
        f_nt,
        f_kq,
        f_kf,
        f_g,
        f_dense,
        f_sink,
        f_levels,
        f_signmag,
        f_ranked,
        f_npk,
        f_npv,
        f_qen
      }
  );
  spa_frames #(
      .FR_W(FR_W)
  ) u_frames (
      .clk,
      .rst_n,
      .f_held,
      .f_start,
      .f_ranked,
      .f_frame({
        f_base,
        f_pf,
        f_nc,
        f_nt,
        f_kq,
        f_kf,
        f_g,
        f_dense,
        f_sink,
        f_levels,
        f_signmag,
        f_ranked,
        f_npk,
        f_npv,
        f_qen
      }),
      .f_free,
      .s1_done,
      .c_busy,
      .k_start,
      .k_frame({
        k_base,
        k_pf,
        k_nc,
        k_nt,
        k_kq,
        k_kf,
        k_g,
        k_dense,
        k_sink,
        k_levels,
        k_signmag,
        k_ranked,
        k_npk,
        k_npv,
        k_qen
      }),
      .k_thr,
      .cent_wait,
      .k_done,
      .load_ok,
      .idle,
      .fpar,
      .kpar
  );

  spa_qbuf u_qbuf (
      .clk,
      .rst_n,
      .w_valid(qw_valid),
      .w_slot (qw_slot),
      .w_data (qw_data),
      .w_par  (fpar),
      .qen    (f_qen),
      .rd_par (kpar),
      .rd_qen (k_qen),
      .rd_addr(q_addr),
      .rd_data(q_data),
      .q_sum
  );

  spa_cent u_cent (
      .clk,
      .rst_n,
      .clear(f_start),
      .q_sum,
      .c_valid,
      .c_ready,
      .c_data,
      .s_valid,
      .s_ready,
      .s_score
  );

  spa_scores u_scores (
      .clk,
      .rst_n,
      .start(f_start),
      .done(s1_done),
      .ranked(f_ranked),
      .n_cand(f_nc),
      .tier_n(f_tn),
      .w_par(fpar),
      .s_valid,
      .s_ready,
      .s_score,
      .mode(t_mode),
      .thr(t_thr),
      .take(t_take),
      .r_par(kpar),
      .r_sel(k_thr),
      .r_addr,
      .r_data
  );

  spa_rank u_rank (
      .clk,
      .rst_n,
      .start(k_start),
      .ranked(k_ranked),
      .dense(k_dense),
      .n_cand(k_nc),
      .page_first(k_pf),
      .np_k(k_npk),
      .np_v(k_npv),
      .thr_ok(k_thr),
      .mode_i(t_mode),
      .thr_i(t_thr),
      .take_i(t_take),
      .r_addr,
      .r_data,
      .p_valid,
      .p_ready,
      .p_page,
      .p_npk,
      .p_npv,
      .p_end
  );

  spa_cfetch u_cfetch (
      .clk,
      .rst_n,
      .start(f_start),
      .img_base(cfg_opnd_base[`MP_ADDR_W+:`MP_ADDR_W]),
      .cent_base(f_base[0+:WORD_W]),
      .page_first(f_pf),
      .n_cand(f_nc),
      .ranked(f_ranked),
      .c_valid(cc_valid),
      .c_ready(cc_ready),
      .c_addr(cc_addr),
      .c_beats(cc_beats),
      .busy(c_busy)
  );

  spa_pfetch u_pfetch (
      .clk,
      .rst_n,
      .start(k_start),
      .img_base(cfg_opnd_base[`MP_ADDR_W+:`MP_ADDR_W]),
      .bases(k_base),
      .n_tail(k_nt),
      .sink(k_sink),
      .levels(k_levels),
      .cent_wait,
      .p_valid,
      .p_ready,
      .p_page,
      .p_npk,
      .p_npv,
      .p_end,
      .cmd_valid(pc_valid),
      .cmd_ready(pc_ready),
      .cmd_kind(pc_kind),
      .cmd_addr(pc_addr),
      .cmd_beats(pc_beats),
      .cmd_np(pc_np),
      .cmd_ntok(pc_ntok)
  );

  spa_sched u_sched (
      .clk,
      .rst_n,
      .p_valid(pc_valid),
      .p_ready(pc_ready),
      .p_kind(pc_kind),
      .p_addr(pc_addr),
      .p_beats(pc_beats),
      .p_np(pc_np),
      .p_ntok(pc_ntok),
      .c_valid(cc_valid),
      .c_ready(cc_ready),
      .c_addr(cc_addr),
      .c_beats(cc_beats),
      .req_valid(rq_valid),
      .req_ready(rq_ready),
      .req_addr(rq_addr),
      .req_beats(rq_beats),
      .cpl,
      .seg_valid(sg_valid),
      .seg_ready(sg_ready),
      .seg_kind(sg_kind),
      .seg_beats(sg_beats),
      .seg_np(sg_np),
      .seg_ntok(sg_ntok)
  );

  // the request registered on its way to the port: the cutter's beat count is 6 levels of
  // logic and the shell takes a request into a LUTRAM write 2.2 ns before the edge (asp
  // synth --shell-io); the cutter counts a request as outstanding once it is here
  asp_rst_bridge u_rst (  // registered reset of the vendored spill register (docs/library.md)
      .clk,
      .rst_n,
      .rst_ni
  );
  spill_register #(
      .T     (logic [`MP_ADDR_W+`MP_BEATS_W-1:0]),  // one request
      .Bypass(1'b0)
  ) u_req (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(rq_valid),
      .ready_o(rq_room),
      .data_i ({rq_addr, rq_beats}),
      .valid_o(req_valid),
      .ready_i(req_ready),
      .data_o ({req_addr, req_beats})
  );
  assign rq_ready = rq_room && rst_ni;  // nothing is taken before the register leaves reset

  spa_route u_route (
      .clk,
      .rst_n,
      .sg_valid,
      .sg_ready,
      .sg_kind,
      .sg_beats,
      .sg_np,
      .sg_ntok,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_last,
      .cpl,
      .c_valid,
      .c_ready,
      .c_data,
      .k_valid,
      .k_ready,
      .k_data,
      .k_kind,
      .k_idx,
      .k_np,
      .k_ntok,
      .v_valid,
      .v_ready,
      .v_data,
      .v_kind,
      .v_idx,
      .v_np,
      .v_ntok
  );

  spa_psplit u_ksplit (
      .clk,
      .rst_n,
      .in_valid(k_valid),
      .in_ready(k_ready),
      .in_data (k_data),
      .in_kind (k_kind),
      .in_idx  (k_idx),
      .in_np   (k_np),
      .in_ntok (k_ntok),
      .o_valid (ks_valid),
      .o_ready (ks_ready),
      .o_data  (ks_data),
      .o_kind  (ks_kind),
      .o_idx   (ks_idx),
      .o_np    (ks_np),
      .o_ntok  (ks_ntok)
  );

  spa_planes #(
      .META_BEATS(K_META)
  ) u_kplanes (
      .clk,
      .rst_n,
      .in_valid(ks_valid),
      .in_ready(ks_ready),
      .in_data(ks_data),
      .in_kind(ks_kind),
      .in_idx(ks_idx),
      .in_np(ks_np),
      .in_ntok(ks_ntok),
      .t_valid(kt_valid),
      .t_ready(kt_ready),
      .t_code(kt_code),
      .t_tok(kt_tok),
      .t_ok(kt_ok),
      .t_last(kt_last),
      .t_raw(kt_raw),
      .t_np(kt_np),
      .t_sv(kt_sv),
      .t_end(kt_end),
      .meta(k_meta),
      .meta_hold(k_busy)  // the next page's levels wait while spa_dot reads these
  );

  spa_dot u_dot (
      .clk,
      .rst_n,
      .k_valid(kt_valid),
      .k_ready(kt_ready),
      .k_code(kt_code),
      .k_tok(kt_tok),
      .k_ok(kt_ok),
      .k_last(kt_last),
      .k_raw(kt_raw),
      .k_np(kt_np),
      .lohi(k_meta),
      .levels(k_levels),
      .signmag(k_signmag),
      .q_addr,
      .q_data,
      .kappa(k_kq),
      .kf(k_kf),
      .y_valid,
      .y_ready,
      .y_y,
      .y_tok,
      .y_ok,
      .y_last,
      .busy(k_busy)
  );

  // the value side's beats are buffered (VBUF beats) so that the in-order response stream
  // moves on to the next page's header and key planes while the value side still weights
  // this page's values: the key side of page p + 1 then runs beside the value side of
  // page p (spa_smax_ybuf holds two entries). VBUF = 0: the stream waits for the value
  // side, as before.
  localparam int unsigned VB_W = `MP_BEAT_W + 2 + IDX_W + NP_W + TV_W;  // a value-side beat
  if (`VBUF > 0) begin : gen_vbuf
    logic [$clog2(`VBUF+1)-1:0] vb_count;
    asp_fifo #(
        .WIDTH(VB_W),
        .DEPTH(`VBUF)
    ) u_vbuf (
        .clk,
        .rst_n,
        .push_valid(v_valid),
        .push_ready(v_ready),
        .push_data ({v_data, v_kind, v_idx, v_np, v_ntok}),
        .pop_valid (vb_valid),
        .pop_ready (vb_ready),
        .pop_data  ({vb_data, vb_kind, vb_idx, vb_np, vb_ntok}),
        .count     (vb_count)
    );
    logic unused_vb;
    assign unused_vb = &{1'b0, vb_count};
  end else begin : gen_no_vbuf
    assign {vb_valid, vb_data, vb_kind, vb_idx, vb_np, vb_ntok} = {
      v_valid, v_data, v_kind, v_idx, v_np, v_ntok
    };
    assign v_ready = vb_ready;
  end

  spa_psplit u_vsplit (
      .clk,
      .rst_n,
      .in_valid(vb_valid),
      .in_ready(vb_ready),
      .in_data (vb_data),
      .in_kind (vb_kind),
      .in_idx  (vb_idx),
      .in_np   (vb_np),
      .in_ntok (vb_ntok),
      .o_valid (vs_valid),
      .o_ready (vs_ready),
      .o_data  (vs_data),
      .o_kind  (vs_kind),
      .o_idx   (vs_idx),
      .o_np    (vs_np),
      .o_ntok  (vs_ntok)
  );

  spa_planes #(
      .META_BEATS(1)
  ) u_vplanes (
      .clk,
      .rst_n,
      .in_valid(vs_valid),
      .in_ready(vs_ready),
      .in_data(vs_data),
      .in_kind(vs_kind),
      .in_idx(vs_idx),
      .in_np(vs_np),
      .in_ntok(vs_ntok),
      .t_valid(vt_valid),
      .t_ready(vt_ready),
      .t_code(vt_code),
      .t_tok(vt_tok),
      .t_ok(vt_ok),
      .t_last(vt_last),
      .t_raw(vt_raw),
      .t_np(vt_np),
      .t_sv(vt_sv),
      .t_end(vt_end),
      .meta(v_meta),
      .meta_hold(1'b0)  // the value side's scales are latched per token (walkthrough)
  );

  spa_smax u_smax (
      .clk,
      .rst_n,
      .start(k_start),
      .y_valid,
      .y_ready,
      .y_y,
      .y_tok,
      .y_ok,
      .y_last,
      .v_valid(vt_valid),
      .v_ready(vt_ready),
      .v_code(vt_code),
      .v_tok(vt_tok),
      .v_ok(vt_ok),
      .v_last(vt_last),
      .v_raw(vt_raw),
      .v_np(vt_np),
      .v_sv(vt_sv),
      .v_end(vt_end),
      .w_valid,
      .w_ready,
      .w_code,
      .w_raw,
      .w_np,
      .w_sv,
      .w_e,
      .w_resc,
      .w_up,
      .w_end
  );

  spa_vacc u_vacc (
      .clk,
      .rst_n,
      .signmag(k_signmag),
      .g(k_g),
      .w_valid,
      .w_ready,
      .w_code,
      .w_raw,
      .w_np,
      .w_sv,
      .w_e,
      .w_resc,
      .w_up,
      .w_end,
      .r_valid,
      .r_ready,
      .r_row,
      .r_den,
      .r_qlast,
      .r_last
  );

  spa_out u_out (
      .clk,
      .rst_n,
      .r_valid,
      .r_ready,
      .r_row,
      .r_den,
      .r_qlast,
      .r_last,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .done(k_done)
  );

  assign req_tag = '0;  // one operand, one tag: responses return in request order

  logic unused;
  assign unused = &{1'b0, cfg_opnd_bytes[0+:`OP_OPND_BYTES_W],
                    cfg_opnd_bytes[`OP_N_OPND*`OP_OPND_BYTES_W-1:2*`OP_OPND_BYTES_W],
                    cfg_opnd_base[0+:`MP_ADDR_W],
                    cfg_opnd_base[`OP_N_OPND*`MP_ADDR_W-1:2*`MP_ADDR_W], rsp_tag, kt_sv, kt_end,
                    v_meta, k_base[0+:WORD_W]};

endmodule : op_spa
