// Module:     op_wr_burst
// Function:   Test unit of the operator shell's write port with long bursts (soft reset
//             during a write burst). A frame is one beat: [31:0] beat index i, [36:32]
//             beats n (1..16), [47:40] gap g. It requests one burst of n beats at beat i
//             of the resident image (operand 1), gives its beats with g idle cycles
//             before each (beat k: the frame with its last 32-bit word plus k), returns
//             the frame and goes on to the next frame without waiting for the burst's
//             acknowledgement; done once every burst is acknowledged.
// Golden:     tests/data/op_wr_burst/wr_burst_model.py::golden
// Latency:    per frame: 1 input beat, the request, n x (g + 1) cycles of beats, 1 output
//             beat
// Interfaces: the operator slot (start, done, cfg_*, in, req/rsp, out);
//             wr [stream]: wr_valid, wr_ready, wr_addr, wr_beats; wd [stream]: wr_dvalid,
//             wr_dready, wr_data, wr_dlast; wr_pending [level]
// Parameters: ADDR_W, BEAT_W, BEAT_BYTES, BEATS_W, TAG_W, OUT_W, FRAMES_W, N_OPND
`include "mp_params.svh"
`include "op_params.svh"
`include "op_wr_params.svh"

module op_wr_burst (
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

    output logic                     wr_valid,
    input  logic                     wr_ready,
    output logic [   `MP_ADDR_W-1:0] wr_addr,
    output logic [  `MP_BEATS_W-1:0] wr_beats,
    output logic                     wr_dvalid,
    input  logic                     wr_dready,
    output logic [   `MP_BEAT_W-1:0] wr_data,
    output logic                     wr_dlast,
    input  logic [`OP_WR_PEND_W-1:0] wr_pending,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  typedef enum logic [2:0] {
    IDLE,
    DESC,
    WREQ,
    GAP,
    WDAT,
    OUT,
    BWAIT
  } state_e;
  localparam int unsigned TOP = `MP_BEAT_W - 32;  // the frame's last word

  state_e state_q, state_d;
  logic [`OP_FRAMES_W-1:0] left_q, left_d;
  logic done_q, done_d;
  logic [`MP_BEAT_W-1:0] frame_q, frame_d;
  logic [`MP_BEATS_W-1:0] k_q, k_d;
  logic [7:0] gap_q, gap_d;
  logic [`MP_BEATS_W-1:0] n;

  assign n         = frame_q[32+:`MP_BEATS_W];
  assign in_ready  = (state_q == DESC);
  assign wr_valid  = (state_q == WREQ);
  assign wr_addr   = cfg_opnd_base[`MP_ADDR_W+:`MP_ADDR_W]
                     + (`MP_ADDR_W'(frame_q[31:0]) << $clog2(`MP_BEAT_BYTES));
  assign wr_beats  = n;
  assign wr_dvalid = (state_q == WDAT);
  assign wr_data   = {frame_q[TOP+:32] + 32'(k_q), frame_q[TOP-1:0]};
  assign wr_dlast  = k_q == n - 1'b1;
  assign req_valid = 1'b0;
  assign req_addr  = '0;
  assign req_beats = '0;
  assign req_tag   = '0;
  assign rsp_ready = 1'b1;
  assign out_valid = (state_q == OUT);
  assign out_data  = frame_q;
  assign out_last  = 1'b1;
  assign done      = done_q;

  always_comb begin
    state_d = state_q;
    left_d  = left_q;
    done_d  = 1'b0;
    frame_d = frame_q;
    k_d     = k_q;
    gap_d   = gap_q;
    unique case (state_q)
      IDLE:
      if (start) begin
        left_d  = cfg_frames;
        state_d = (cfg_frames == '0) ? IDLE : DESC;
        done_d  = (cfg_frames == '0);
      end
      DESC:
      if (in_valid) begin
        frame_d = in_data;
        k_d     = '0;
        state_d = WREQ;
      end
      WREQ:
      if (wr_ready) begin
        gap_d   = frame_q[40+:8];
        state_d = (frame_q[40+:8] == '0) ? WDAT : GAP;
      end
      GAP: begin
        gap_d = gap_q - 1'b1;
        if (gap_q == 8'd1) state_d = WDAT;
      end
      WDAT:
      if (wr_dready) begin
        k_d     = k_q + 1'b1;
        gap_d   = frame_q[40+:8];
        state_d = wr_dlast ? OUT : (frame_q[40+:8] == '0) ? WDAT : GAP;
      end
      OUT:
      if (out_ready) begin
        left_d  = left_q - `OP_FRAMES_W'(1);
        state_d = (left_q == `OP_FRAMES_W'(1)) ? BWAIT : DESC;
      end
      BWAIT:
      if (wr_pending == '0) begin
        state_d = IDLE;
        done_d  = 1'b1;
      end
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      left_q  <= '0;
      done_q  <= 1'b0;
      frame_q <= '0;
      k_q     <= '0;
      gap_q   <= '0;
    end else begin
      state_q <= state_d;
      left_q  <= left_d;
      done_q  <= done_d;
      frame_q <= frame_d;
      k_q     <= k_d;
      gap_q   <= gap_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, cfg_user, cfg_opnd_base[0+:`MP_ADDR_W],
                    cfg_opnd_base[`OP_N_OPND*`MP_ADDR_W-1:2*`MP_ADDR_W], cfg_opnd_bytes,
                    in_last, req_ready, rsp_valid, rsp_data, rsp_tag, rsp_last};

endmodule : op_wr_burst
