// Module:     st_mp_feed
// Function:   Places a stream unit in the memory-path kernel: an mp_passthrough reads
//             cfg_len beats, st_source gates them by the job's offer pattern, asp_width
//             re-cuts them into the unit's IN_W frames (st_frames ends one every frame_beats
//             beats) and st_frames re-cuts the unit's output into read beats for the
//             kernel's consumer; done pulses after the final frame's out_last handshake.
// Golden:     model/feed.py::run
// Latency:    as mp_passthrough plus the re-cuts (serialising: combinational; packing:
//             1 cycle each); the table is read in the 2 cycles after start
// Interfaces: start, done, cfg_base, cfg_len, cfg_user, tbl_addr, tbl_data, req_*, rsp_*,
//             out_* (the memory-path unit interface); u_cfg_user (to the unit);
//             u_in_valid/u_in_ready/u_in_data/u_in_last (stream to the unit, IN_W);
//             u_out_valid/u_out_ready/u_out_data/u_out_last (stream from the unit, OUT_W);
//             u_job_last (the unit's output word is the job's last)
// Parameters: BEAT_W, OUT_W (MP_OUT_W = BEAT_W), BEATS_W, TAG_W, ADDR_W, LEN_W, CFG_W,
//             TBL_AW, TBL_DW (memory-path); IN_W, OUT_W, CFG_W (stream: ST_*)
`include "mp_params.svh"
`include "st_params.svh"

module st_mp_feed (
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
    output logic                 out_last,

    output logic [`ST_CFG_W-1:0] u_cfg_user,
    output logic                 u_in_valid,
    input  logic                 u_in_ready,
    output logic [ `ST_IN_W-1:0] u_in_data,
    output logic                 u_in_last,
    input  logic                 u_out_valid,
    output logic                 u_out_ready,
    input  logic [`ST_OUT_W-1:0] u_out_data,
    input  logic                 u_out_last,
    output logic                 u_job_last
);

  if (`MP_OUT_W != `MP_BEAT_W || `ST_CFG_W > `MP_CFG_W) begin : gen_check_widths
    $error("st_mp_feed: needs OUT_BEATS = 1 and a stream cfg_user no wider than the kernel's");
  end

  logic r_valid, r_ready, r_last;  // read beats from the reader, last on the job's final
  logic [`MP_OUT_W-1:0] r_data;
  logic b_valid, b_ready, b_last, b_frame_last;  // the same, after the source's gate
  logic [`MP_OUT_W-1:0] b_data;
  logic [`MP_TBL_DW-1:0] frame_beats;
  logic [`MP_TBL_AW-1:0] reader_tbl_addr;  // the reader reads no table: unused
  logic reader_done;  // mp_passthrough's own done: unused (the final out_last ends a job)
  logic frames_done, done_q, done_d;

  mp_passthrough u_reader (
      .clk,
      .rst_n,
      .start,
      .done     (reader_done),
      .cfg_base,
      .cfg_len,
      .cfg_user,
      .tbl_addr (reader_tbl_addr),
      .tbl_data,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .out_valid(r_valid),
      .out_ready(r_ready),
      .out_data (r_data),
      .out_last (r_last)
  );

  st_source u_source (
      .clk,
      .rst_n,
      .start,
      .tbl_addr,
      .tbl_data,
      .frame_beats,
      .b_valid(r_valid),
      .b_ready(r_ready),
      .b_data (r_data),
      .b_last (r_last),
      .g_valid(b_valid),
      .g_ready(b_ready),
      .g_data (b_data),
      .g_last (b_last)
  );

  asp_width #(
      .IN_W (`MP_OUT_W),
      .OUT_W(`ST_IN_W)
  ) u_in_cut (
      .clk,
      .rst_n,
      .in_valid (b_valid),
      .in_ready (b_ready),
      .in_data  (b_data),
      .in_last  (b_frame_last),
      .out_valid(u_in_valid),
      .out_ready(u_in_ready),
      .out_data (u_in_data),
      .out_last (u_in_last)
  );

  st_frames u_frames (
      .clk,
      .rst_n,
      .start,
      .frame_beats,
      .b_valid,
      .b_ready,
      .b_last,
      .b_frame_last,
      .u_out_valid,
      .u_out_ready,
      .u_out_data,
      .u_out_last,
      .job_last(u_job_last),
      .k_valid (out_valid),
      .k_ready (out_ready),
      .k_data  (out_data),
      .k_last  (out_last),
      .done    (frames_done)
  );

  // An empty job (cfg_len = 0) ends at once: no frame, no output.
  assign done_d = start && cfg_len == '0;

  always_ff @(posedge clk) begin
    if (!rst_n) done_q <= 1'b0;
    else done_q <= done_d;
  end

  assign done       = done_q || frames_done;
  assign u_cfg_user = cfg_user[`ST_CFG_W-1:0];

  logic unused;
  assign unused = &{1'b0, reader_done, reader_tbl_addr};

endmodule : st_mp_feed
