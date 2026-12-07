// Module:     mp_dup
// Function:   Expanding example unit: reads cfg_len beats from cfg_base in maximum-length
//             sequential requests and emits every beat twice (x0 x0 x1 x1 ...), OUT_BEATS
//             read-beat lanes to an output beat: at OUT_BEATS = 2 one input beat makes one
//             output beat {x, x}, so the output no longer caps the port at one half.
// Golden:     model/dup.py::run
// Latency:    first request 1 cycle after start; OUT_BEATS = 1: a beat leaves
//             combinationally (twice), 2: combinationally, 4: 1 cycle after the second beat
// Interfaces: job [req/resp]: start, done (pulses);
//             config [static]: cfg_base, cfg_len, cfg_user (stable from start to done;
//               cfg_user unused);
//             side table [memory]: tbl_addr -> tbl_data (unused);
//             req [stream]: req_* (requests out, tag 0);
//             rsp [stream]: rsp_* (responses in);
//             out [stream]: out_* (output, OUT_W bits, out_last on the job's last beat)
// Parameters: BEAT_W, BEAT_BYTES, MAX_BURST, BEATS_W, TAG_W, ADDR_W, LEN_W, CFG_W,
//             TBL_AW, TBL_DW, PAGE_BEATS, OUT_W
`include "mp_params.svh"

module mp_dup (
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

  localparam int unsigned CUT_BEATS_W = $clog2(`MP_MAX_BURST + 1);  // the cut's length bits

  typedef enum logic {
    IDLE,
    RUN
  } state_e;

  state_e state_q, state_d;
  logic [`MP_LEN_W-1:0] sent_q, sent_d;  // beats forwarded
  logic done_q, done_d;
  logic cpl_q, cpl_d;  // a request issued last cycle: the cut's completion
  logic [CUT_BEATS_W-1:0] beats;  // this request's length
  logic req_fire, out_fire, beat_fire, beat_last, cmd_ready, cut_idle;

  // The requests: the library's burst cut, one command per job (cfg_len beats from
  // cfg_base), cut at MAX_BURST beats and at page ends. No limit on requests in flight
  // here (the read adapter bounds them): a request counts as completed the cycle after
  // it issued, so with MAX_OUT = 2 the cut never holds one back.
  asp_burst_cut #(
      .ADDR_W    (`MP_ADDR_W),
      .LEN_W     (`MP_LEN_W),
      .BEAT_BYTES(`MP_BEAT_BYTES),
      .PAGE_BYTES(`MP_PAGE_BEATS * `MP_BEAT_BYTES),
      .MAX_BURST (`MP_MAX_BURST),
      .MAX_OUT   (2)
  ) u_cut (
      .clk,
      .rst_n,
      .cmd_valid(state_q == IDLE && start),
      .cmd_ready,
      .cmd_addr (cfg_base),
      .cmd_beats(cfg_len),
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats(beats),
      .cpl      (cpl_q),
      .idle     (cut_idle)
  );

  assign req_beats = `MP_BEATS_W'(beats);
  assign req_tag   = '0;
  assign req_fire  = req_valid && req_ready;
  assign cpl_d     = req_fire;

  // Every read beat becomes the pair {x, x}, re-cut into OUT_W output beats.
  assign beat_last = (sent_q == cfg_len - `MP_LEN_W'(1));
  assign beat_fire = rsp_valid && rsp_ready;
  assign out_fire  = out_valid && out_ready;
  assign done      = done_q;
  assign tbl_addr  = '0;

  asp_width #(
      .IN_W (2 * `MP_BEAT_W),
      .OUT_W(`MP_OUT_W)
  ) u_width (
      .clk,
      .rst_n,
      .in_valid(rsp_valid),
      .in_ready(rsp_ready),
      .in_data ({rsp_data, rsp_data}),
      .in_last (beat_last),
      .out_valid,
      .out_ready,
      .out_data,
      .out_last
  );

  always_comb begin
    state_d = state_q;
    sent_d  = sent_q;
    done_d  = 1'b0;
    if (state_q == IDLE && start) begin
      sent_d  = '0;
      state_d = (cfg_len == '0) ? IDLE : RUN;
      done_d  = (cfg_len == '0);
    end else if (state_q == RUN) begin
      if (beat_fire) sent_d = sent_q + `MP_LEN_W'(1);
      if (out_fire && out_last) begin
        state_d = IDLE;
        done_d  = 1'b1;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      sent_q  <= '0;
      done_q  <= 1'b0;
      cpl_q   <= 1'b0;
    end else begin
      state_q <= state_d;
      sent_q  <= sent_d;
      done_q  <= done_d;
      cpl_q   <= cpl_d;
    end
  end

  // Interface signals this unit does not use.
  logic unused;
  assign unused = &{1'b0, cfg_user, tbl_data, rsp_tag, rsp_last, cmd_ready, cut_idle};

endmodule : mp_dup
