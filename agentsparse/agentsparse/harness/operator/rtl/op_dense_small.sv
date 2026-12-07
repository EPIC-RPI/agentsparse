// Module:     op_dense_small
// Function:   A small exact matvec operator, y = W x (+ b): frames of N_IN int8
//             activations in (N_IN = 32 x cfg_user[15:0]), resident int8 weights W
//             [32, N_IN] column-major (operand 1, one 32-byte beat per column), optional
//             resident int32 bias b [32] (operand 2, cfg_user[16]), 32 int32 sums out per
//             frame. Two resident operands, read one after the other (a fence).
// Golden:     model/dense_small.py::dense_small
// Latency:    per frame about N_IN cycles of columns (one weight beat each) plus
//             DS_OUT_BEATS output beats; done 1 cycle after the last frame's last beat
// Interfaces: start, done (pulses, one per call); cfg_user, cfg_frames, cfg_opnd_base,
//             cfg_opnd_bytes (stable for the call); in_* (activations); req_*, rsp_*
//             (resident reads, tag 0); out_* (results)
// Parameters: ADDR_W, BEATS_W, TAG_W, BEAT_W, OUT_W, CFG_W, FRAMES_W, N_OPND,
//             OPND_BYTES_W, DS_NB_W, DS_BIAS_BIT
`include "mp_params.svh"
`include "op_params.svh"

module op_dense_small (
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

  localparam int unsigned W_OPND = 1;  // operand-table entry of the weights

  // one int8 weight per output lane in a beat (model/config.py check_dense_small): a header
  // rendered at another BEAT_W without op_dense_small's DS_LANES must not elaborate it
  if (`OP_DS_LANES * 8 != `MP_BEAT_W) begin : gen_check_lanes
    $error("op_dense_small: DS_LANES * 8 must equal BEAT_W (set DS_LANES = BEAT_W / 8)");
  end
  localparam int unsigned B_OPND = 2;  // operand-table entry of the bias

  logic bias, bias_loaded, frame_done;
  logic [`OP_FRAMES_W-1:0] left_q, left_d;  // frames whose output has not left
  logic done_q, done_d;

  assign bias = cfg_user[`OP_DS_BIAS_BIT];

  op_ds_fetch u_fetch (
      .clk,
      .rst_n,
      .start,
      .frames(cfg_frames),
      .nb    (cfg_user[`OP_DS_NB_W-1:0]),
      .bias,
      .w_base(cfg_opnd_base[`MP_ADDR_W*W_OPND+:`MP_ADDR_W]),
      .b_base(cfg_opnd_base[`MP_ADDR_W*B_OPND+:`MP_ADDR_W]),
      .bias_loaded,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag
  );

  op_ds_mac u_mac (
      .clk,
      .rst_n,
      .start,
      .bias,
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .bias_loaded,
      .frame_done
  );

  // done: once cfg_frames output frames have left (cfg_frames = 0: at once).
  always_comb begin
    left_d = left_q;
    done_d = 1'b0;
    if (start) begin
      left_d = cfg_frames;
      done_d = (cfg_frames == '0);
    end else if (frame_done && left_q != '0) begin
      left_d = left_q - `OP_FRAMES_W'(1);
      done_d = (left_q == `OP_FRAMES_W'(1));
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      left_q <= '0;
      done_q <= 1'b0;
    end else begin
      left_q <= left_d;
      done_q <= done_d;
    end
  end

  assign done = done_q;

  logic unused;
  assign unused = &{1'b0, cfg_user, cfg_opnd_base, cfg_opnd_bytes, rsp_tag, rsp_last};

endmodule : op_dense_small
