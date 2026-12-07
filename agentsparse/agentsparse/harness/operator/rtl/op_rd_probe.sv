// Module:     op_rd_probe
// Function:   A plain reader for calibrating memory: each input frame (one beat) names a
//             read pattern, and the unit reads COUNT bursts of BEATS beats from its
//             resident operand (entry 1) at base + OFFSET + ((i * STRIDE) & MASK),
//             i = 0 .. COUNT-1, then returns one output beat, the XOR of every beat read
//             (requests do not wait for responses).
// Golden:     model/rd_probe.py::rd_probe
// Latency:    first request 1 cycle after the frame's beat is taken; the output beat 1
//             cycle after the frame's last response beat; done 1 cycle after the last
//             output beat (cfg_frames = 0: after start)
// Interfaces: start [pulse]: start; done [pulse]: done;
//             cfg [static]: cfg_user, cfg_frames, cfg_opnd_base, cfg_opnd_bytes (entry 1:
//               the image);
//             in [stream]: in_valid, in_ready, in_data, in_last (one beat per frame:
//               [31:0] OFFSET, [63:32] COUNT, [95:64] STRIDE, [127:96] MASK, [132:128]
//               BEATS 1..16);
//             req [stream]: req_valid, req_ready, req_addr, req_beats, req_tag (one tag);
//             rsp [stream]: rsp_valid, rsp_ready, rsp_data, rsp_tag, rsp_last (always
//               ready);
//             out [stream]: out_valid, out_ready, out_data, out_last (one beat per frame)
// Parameters: ADDR_W, BEATS_W, TAG_W, BEAT_W, OUT_W, CFG_W, FRAMES_W, N_OPND, OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_rd_probe (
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

  typedef enum logic [1:0] {
    IDLE,
    TAKE,
    READ,
    OUT
  } state_e;

  localparam int unsigned W = 32;  // descriptor field width (OFFSET, COUNT, STRIDE, MASK)
  localparam int unsigned F_CNT = 32, F_STR = 64, F_MSK = 96, F_BTS = 128;  // field LSBs
  localparam int unsigned DESC_W = F_BTS + 5;  // descriptor bits used (BEATS: 5 bits)

  state_e state_q, state_d;
  logic [`OP_FRAMES_W-1:0] left_q, left_d;  // frames still to return
  logic [`MP_ADDR_W-1:0] origin_q, origin_d;  // base + OFFSET
  logic [`MP_ADDR_W-1:0] addr_q, addr_d;  // the next request's address
  logic [W-1:0] issue_q, issue_d, back_q, back_d;  // bursts to request; bursts to receive
  logic [W-1:0] stride_q, stride_d, mask_q, mask_d, walk_q, walk_d;  // walk: i x STRIDE
  logic [`MP_BEATS_W-1:0] beats_q, beats_d;
  logic [`MP_BEAT_W-1:0] fold_q, fold_d;  // XOR of the frame's beats
  logic done_q, done_d;
  logic take, issue, beat, burst_end, frame_out;

  if (`MP_BEAT_W < DESC_W || `MP_OUT_W != `MP_BEAT_W) begin : gen_check
    $error("op_rd_probe: a 133-bit descriptor in one input beat, one output beat per frame");
  end

  assign take      = (state_q == TAKE) && in_valid;
  assign issue     = req_valid && req_ready;
  assign beat      = rsp_valid && rsp_ready;
  assign burst_end = beat && rsp_last;
  assign frame_out = out_valid && out_ready;
  assign in_ready  = (state_q == TAKE);
  assign req_valid = (state_q == READ) && (issue_q != '0);
  assign req_addr  = addr_q;
  assign req_beats = beats_q;
  assign req_tag   = '0;
  assign rsp_ready = 1'b1;
  assign out_valid = (state_q == OUT);
  assign out_data  = fold_q;
  assign out_last  = 1'b1;
  assign done      = done_q;

  always_comb begin
    state_d  = state_q;
    left_d   = left_q;
    origin_d = origin_q;
    addr_d   = addr_q;
    issue_d  = issue_q - W'(issue);
    back_d   = back_q - W'(burst_end);
    stride_d = stride_q;
    mask_d   = mask_q;
    walk_d   = walk_q;
    beats_d  = beats_q;
    fold_d   = beat ? (fold_q ^ rsp_data) : fold_q;
    done_d   = 1'b0;
    if (issue) begin
      walk_d = walk_q + stride_q;
      addr_d = origin_q + `MP_ADDR_W'(walk_d & mask_q);
    end
    unique case (state_q)
      IDLE:
      if (start) begin
        left_d  = cfg_frames;
        state_d = (cfg_frames == '0) ? IDLE : TAKE;
        done_d  = (cfg_frames == '0);
      end
      TAKE:
      if (take) begin
        origin_d = cfg_opnd_base[`MP_ADDR_W+:`MP_ADDR_W] + `MP_ADDR_W'(in_data[0+:W]);
        addr_d   = origin_d;
        issue_d  = in_data[F_CNT+:W];
        back_d   = in_data[F_CNT+:W];
        stride_d = in_data[F_STR+:W];
        mask_d   = in_data[F_MSK+:W];
        beats_d  = in_data[F_BTS+:`MP_BEATS_W];
        walk_d   = '0;
        fold_d   = '0;
        state_d  = READ;
      end
      READ: if (back_q == '0 || (back_q == W'(1) && burst_end)) state_d = OUT;
      default:
      if (frame_out) begin
        left_d = left_q - `OP_FRAMES_W'(1);
        if (left_q == `OP_FRAMES_W'(1)) begin
          state_d = IDLE;
          done_d  = 1'b1;
        end else begin
          state_d = TAKE;
        end
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q  <= IDLE;
      left_q   <= '0;
      origin_q <= '0;
      addr_q   <= '0;
      issue_q  <= '0;
      back_q   <= '0;
      stride_q <= '0;
      mask_q   <= '0;
      walk_q   <= '0;
      beats_q  <= '0;
      fold_q   <= '0;
      done_q   <= 1'b0;
    end else begin
      state_q  <= state_d;
      left_q   <= left_d;
      origin_q <= origin_d;
      addr_q   <= addr_d;
      issue_q  <= issue_d;
      back_q   <= back_d;
      stride_q <= stride_d;
      mask_q   <= mask_d;
      walk_q   <= walk_d;
      beats_q  <= beats_d;
      fold_q   <= fold_d;
      done_q   <= done_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, cfg_user, cfg_opnd_base[0+:`MP_ADDR_W],
                    cfg_opnd_base[`OP_N_OPND*`MP_ADDR_W-1:2*`MP_ADDR_W], cfg_opnd_bytes,
                    in_last, in_data[`MP_BEAT_W-1:F_BTS+`MP_BEATS_W], rsp_tag};

endmodule : op_rd_probe
