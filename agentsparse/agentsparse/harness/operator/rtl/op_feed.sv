// Module:     op_feed
// Function:   The input feeder: an mp_passthrough reads the stream operand (nbytes from
//             base, whole beats) in maximum-length requests and presents it, beat by beat
//             in order, as the unit's input stream, with in_last on the last beat of every
//             frame of frame_bytes.
// Golden:     model/feed.py::frames
// Latency:    as mp_passthrough: first request 1 cycle after start; a response beat
//             leaves combinationally
// Interfaces: start (pulse), base, nbytes, frame_bytes (stable for the call); req_*,
//             rsp_* (the feeder's read port, to its mp_rd_adapter); in_valid/in_ready/
//             in_data/in_last (input stream to the unit); idle (no beat left to deliver);
//             ev (the read port's counter events: request, response, their stalls)
// Parameters: ADDR_W, BEAT_W, BEAT_BYTES, BEATS_W, TAG_W, LEN_W, CFG_W, TBL_AW, TBL_DW,
//             OPND_BYTES_W, FEED_EV_W
`include "mp_params.svh"
`include "op_params.svh"

module op_feed (
    input logic clk,
    input logic rst_n,

    input logic                        start,
    input logic [      `MP_ADDR_W-1:0] base,
    input logic [`OP_OPND_BYTES_W-1:0] nbytes,
    input logic [`OP_OPND_BYTES_W-1:0] frame_bytes,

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

    output logic                  in_valid,
    input  logic                  in_ready,
    output logic [`MP_BEAT_W-1:0] in_data,
    output logic                  in_last,

    output logic                     idle,
    output logic [`OP_FEED_EV_W-1:0] ev
);

  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits

  logic [`MP_LEN_W-1:0] beats, frame_beats;  // the call's beats; beats per frame
  logic [`MP_LEN_W-1:0] pos_q, pos_d;  // beat index inside the current frame
  logic [`MP_LEN_W-1:0] left_q, left_d;  // beats not yet delivered
  logic reader_done, reader_last, fire;
  logic [`MP_TBL_AW-1:0] tbl_addr;

  assign beats       = `MP_LEN_W'(nbytes >> BB_BITS);
  assign frame_beats = `MP_LEN_W'(frame_bytes >> BB_BITS);

  mp_passthrough u_reader (
      .clk,
      .rst_n,
      .start,
      .done     (reader_done),
      .cfg_base (base),
      .cfg_len  (beats),
      .cfg_user ('0),
      .tbl_addr,
      .tbl_data ('0),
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
      .out_valid(in_valid),
      .out_ready(in_ready),
      .out_data (in_data),
      .out_last (reader_last)
  );

  assign fire = in_valid && in_ready;
  assign ev = {
    req_valid && req_ready, rsp_valid && rsp_ready, req_valid && !req_ready, rsp_valid && !rsp_ready
  };
  assign in_last = (pos_q == frame_beats - `MP_LEN_W'(1));
  assign idle = (left_q == '0);

  always_comb begin
    pos_d  = pos_q;
    left_d = left_q;
    if (start) begin
      pos_d  = '0;
      left_d = beats;
    end else if (fire) begin
      pos_d  = in_last ? '0 : pos_q + `MP_LEN_W'(1);
      left_d = left_q - `MP_LEN_W'(1);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pos_q  <= '0;
      left_q <= '0;
    end else begin
      pos_q  <= pos_d;
      left_q <= left_d;
    end
  end

  // mp_passthrough's own done and job-end flag: the frames, not the reader, end a call.
  logic unused;
  assign unused = &{1'b0, reader_done, reader_last, tbl_addr};

endmodule : op_feed
