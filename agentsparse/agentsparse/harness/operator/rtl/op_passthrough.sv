// Module:     op_passthrough
// Function:   The simplest operator unit: every input frame comes out unchanged as an
//             output frame (beats and in_last forwarded), and done pulses once
//             cfg_frames frames have left. It reads no resident data.
// Golden:     model/passthrough.py::passthrough
// Latency:    combinational (an input beat leaves in the cycle it arrives); done 1 cycle
//             after the last frame's out_last handshake (cfg_frames = 0: after start)
// Interfaces: start, done (pulses, one per call); cfg_user, cfg_frames, cfg_opnd_base,
//             cfg_opnd_bytes (stable for the call; only cfg_frames used); in_valid/
//             in_ready/in_data/in_last (input stream); req_* (never valid); rsp_* (always
//             ready); out_valid/out_ready/out_data/out_last (output stream)
// Parameters: ADDR_W, BEATS_W, TAG_W, BEAT_W, OUT_W, CFG_W, FRAMES_W, N_OPND, OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_passthrough (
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

  typedef enum logic {
    IDLE,
    RUN
  } state_e;

  state_e state_q, state_d;
  logic [`OP_FRAMES_W-1:0] left_q, left_d;  // frames still to leave
  logic done_q, done_d;
  logic frame_end;

  assign in_ready  = (state_q == RUN) && out_ready;
  assign out_valid = (state_q == RUN) && in_valid;
  assign out_data  = `MP_OUT_W'(in_data);
  assign out_last  = in_last;
  assign frame_end = out_valid && out_ready && out_last;
  assign req_valid = 1'b0;
  assign req_addr  = '0;
  assign req_beats = '0;
  assign req_tag   = '0;
  assign rsp_ready = 1'b1;
  assign done      = done_q;

  always_comb begin
    state_d = state_q;
    left_d  = left_q;
    done_d  = 1'b0;
    if (state_q == IDLE && start) begin
      left_d  = cfg_frames;
      state_d = (cfg_frames == '0) ? IDLE : RUN;
      done_d  = (cfg_frames == '0);
    end else if (state_q == RUN && frame_end) begin
      left_d = left_q - `OP_FRAMES_W'(1);
      if (left_q == `OP_FRAMES_W'(1)) begin
        state_d = IDLE;
        done_d  = 1'b1;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      left_q  <= '0;
      done_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      left_q  <= left_d;
      done_q  <= done_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, cfg_user, cfg_opnd_base, cfg_opnd_bytes, req_ready, rsp_valid,
                    rsp_data, rsp_tag, rsp_last};

endmodule : op_passthrough
