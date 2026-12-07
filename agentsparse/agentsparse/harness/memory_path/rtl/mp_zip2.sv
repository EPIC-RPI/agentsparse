// Module:     mp_zip2
// Function:   Multi-stream example unit: reads 2 (or 1, 4) regions as streams on their own
//             tags and emits their beats interleaved a0 b0 a1 b1 ..., OUT_BEATS to an
//             output beat. A gather FIFO per stream absorbs the skew between streams;
//             credits keep each stream's beats in flight within its FIFO, so a response is
//             never refused and the unit cannot deadlock.
// Golden:     model/zip2.py::run
// Latency:    first request 2 cycles after start; a beat leaves its FIFO 1 cycle after
//             its response and the output register 1 cycle later
// Interfaces: job [req/resp]: start, done (pulses);
//             config [static]: cfg_base (page aligned), cfg_len (beats per stream), cfg_user
//               (log2 streams [1:0], credit [15:8], stride in pages [31:16]) (stable from
//               start to done);
//             side table [memory]: tbl_addr -> tbl_data (unused);
//             req [stream]: req_* (requests out, tag = stream);
//             rsp [stream]: rsp_* (responses in, tags interleaved);
//             out [stream]: out_* (output, OUT_W bits)
// Parameters: BEAT_W, OUT_W, OUT_BEATS, TAG_W, ADDR_W, LEN_W, CFG_W, TBL_AW, TBL_DW,
//             BEATS_W, ZIP_MAX_STREAMS, ZIP_FIFO_DEPTH, ZIP_LOG2S_W, ZIP_CREDIT_LSB,
//             ZIP_CREDIT_W, ZIP_STRIDE_LSB, ZIP_STRIDE_W
`include "mp_params.svh"

module mp_zip2 (
    input logic clk,
    input logic rst_n,

    input  logic                  start,
    output logic                  done,
    input  logic [`MP_ADDR_W-1:0] cfg_base,
    input  logic [ `MP_LEN_W-1:0] cfg_len,
    input  logic [ `MP_CFG_W-1:0] cfg_user,

    output logic [`MP_TBL_AW-1:0] tbl_addr,
    input  logic [`MP_TBL_DW-1:0] tbl_data,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,
    input  logic [ `MP_TAG_W-1:0] rsp_tag,
    input  logic                  rsp_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  // Streams: as many as the tags allow, at most ZIP_MAX_STREAMS.
  localparam int unsigned S = ((1 << `MP_TAG_W) < `MP_ZIP_MAX_STREAMS) ? (1 << `MP_TAG_W)
      : `MP_ZIP_MAX_STREAMS;
  localparam int unsigned OB = `MP_OUT_BEATS;  // read beats (lanes) per output beat
  localparam int unsigned LOG2_OB = $clog2(OB);
  localparam int unsigned G_W = $clog2(S) + 1;  // group index bits (a group = OB streams)

  if (OB > S) begin : gen_check_lanes
    $error("mp_zip2: OUT_BEATS must not exceed the streams the tags allow");
  end

  typedef enum logic {
    IDLE,
    RUN
  } state_e;

  state_e state_q, state_d;
  logic [`MP_LEN_W-1:0] sent_q, sent_d;  // output beats loaded
  logic [G_W-1:0] grp_q, grp_d;  // group whose heads form the next output beat
  logic ov_q, ov_d, ol_q, ol_d, done_q, done_d;
  logic [`MP_OUT_W-1:0] od_q, od_d;
  logic [`MP_ZIP_LOG2S_W-1:0] log2s;
  logic [`MP_LEN_W-1:0] total;  // output beats of the job
  logic [G_W-1:0] last_grp;
  logic [S-1:0] hv, push_ok, pop;  // FIFO heads valid, room, pops
  logic [S-1:0][`MP_BEAT_W-1:0] hd;  // FIFO heads
  logic [S-1:0][$clog2(`MP_ZIP_FIFO_DEPTH+1)-1:0] fill;  // FIFO occupancy (not used)
  logic [`MP_OUT_W-1:0] word;
  logic heads_ok, load, out_fire;

  assign log2s = cfg_user[`MP_ZIP_LOG2S_W-1:0];
  assign total = (cfg_len << log2s) >> LOG2_OB;
  assign last_grp = G_W'((1 << log2s) >> LOG2_OB) - G_W'(1);

  mp_zip_issue #(
      .S(S)
  ) u_issue (
      .clk,
      .rst_n,
      .start (start && state_q == IDLE),
      .cfg_base,
      .cfg_len,
      .log2s,
      .credit(cfg_user[`MP_ZIP_CREDIT_LSB+:`MP_ZIP_CREDIT_W]),
      .stride(cfg_user[`MP_ZIP_STRIDE_LSB+:`MP_ZIP_STRIDE_W]),
      .pop,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag
  );

  for (genvar s = 0; s < S; s++) begin : gen_fifo
    asp_fifo #(
        .WIDTH(`MP_BEAT_W),
        .DEPTH(`MP_ZIP_FIFO_DEPTH)
    ) u_fifo (
        .clk,
        .rst_n,
        .push_valid(rsp_valid && int'(rsp_tag) == s),
        .push_ready(push_ok[s]),
        .push_data (rsp_data),
        .pop_valid (hv[s]),
        .pop_ready (pop[s]),
        .pop_data  (hd[s]),
        .count     (fill[s])
    );
  end

  // Lane j of an output beat is stream grp * OB + j; the beat waits for all its heads.
  always_comb begin
    rsp_ready = 1'b0;
    heads_ok = 1'b1;
    word = '0;
    for (int unsigned s = 0; s < S; s++) begin
      if (int'(rsp_tag) == s) rsp_ready = push_ok[s];
      if ((s >> LOG2_OB) == int'(grp_q)) begin
        heads_ok = heads_ok && hv[s];
        word[`MP_BEAT_W*(s%OB)+:`MP_BEAT_W] = hd[s];
      end
    end
  end

  assign load = (state_q == RUN) && (sent_q != total) && heads_ok && (!ov_q || out_ready);
  assign out_fire = ov_q && out_ready;
  assign out_valid = ov_q;
  assign out_data = od_q;
  assign out_last = ol_q;
  assign done = done_q;
  assign tbl_addr = '0;

  always_comb begin
    for (int unsigned s = 0; s < S; s++) pop[s] = load && ((s >> LOG2_OB) == int'(grp_q));
    state_d = state_q;
    sent_d = load ? sent_q + `MP_LEN_W'(1) : sent_q;
    grp_d = load ? ((grp_q == last_grp) ? '0 : grp_q + G_W'(1)) : grp_q;
    ov_d = load || (ov_q && !out_ready);
    od_d = load ? word : od_q;
    ol_d = load ? (sent_q == total - `MP_LEN_W'(1)) : ol_q;
    done_d = 1'b0;
    if (state_q == IDLE && start) begin
      sent_d  = '0;
      grp_d   = '0;
      state_d = (cfg_len == '0) ? IDLE : RUN;
      done_d  = (cfg_len == '0);
    end else if (state_q == RUN && out_fire && out_last) begin
      state_d = IDLE;
      done_d  = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      sent_q  <= '0;
      grp_q   <= '0;
      ov_q    <= 1'b0;
      ol_q    <= 1'b0;
      od_q    <= '0;
      done_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      sent_q  <= sent_d;
      grp_q   <= grp_d;
      ov_q    <= ov_d;
      ol_q    <= ol_d;
      od_q    <= od_d;
      done_q  <= done_d;
    end
  end

  // Interface signals this unit does not use.
  logic unused;
  assign unused = &{1'b0, tbl_data, rsp_last, cfg_user[`MP_ZIP_CREDIT_LSB-1:`MP_ZIP_LOG2S_W], fill};

endmodule : mp_zip2
