// Module:     attn_k
// Function:   The attention unit at the decode kernel's boundary: op_spa (unchanged, from
//             an earlier attention study of this project) between ak_gtap and ak_fill, so that every input
//             frame gives exactly one output frame (the kernel's error rule, its contract
//             3.9). The ports are op_spa's, the operator slot's: asp export rtl --wrap tapa
//             maps them to the kernel's streams S22 (in), S23 (req), S24 (rsp), S27 (out).
// Golden:     model/attn_k.py::golden
// Latency:    op_spa's: ak_gtap and ak_fill add no cycle to a frame (combinational);
//             done 1 cycle after op_spa's, later only while a filler frame is still owed
// Interfaces: call [req/resp]: start, done, cfg_user, cfg_frames, cfg_opnd_base,
//             cfg_opnd_bytes (cfg_opnd_base[1]: the KV image, the kernel's {0, 2^31});
//             in [stream]: in_valid, in_ready, in_data, in_last;
//             req [stream]: req_valid, req_ready, req_addr, req_beats, req_tag;
//             rsp [stream]: rsp_valid, rsp_ready, rsp_data, rsp_tag, rsp_last;
//             out [stream]: out_valid, out_ready, out_data, out_last
// Parameters: AK_DEPTH (owed-frame queue entries); ADDR_W, BEATS_W, BEAT_W, CFG_W, OUT_W, TAG_W
//             (MP_*), FRAMES_W, N_OPND, OPND_BYTES_W (OP_*), the slot's widths; op_spa's own
`include "mp_params.svh"
`include "op_params.svh"
`include "params.svh"

module attn_k (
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

  localparam int unsigned FLAG_W = 1;  // one owed-frame flag

  // the frames into op_spa
  logic u_in_valid, u_in_ready, u_in_last;
  logic [`MP_BEAT_W-1:0] u_in_data;
  // op_spa's output frames
  logic u_out_valid, u_out_ready, u_out_last;
  logic [`MP_OUT_W-1:0] u_out_data;
  // the owed-frame queue
  logic f_push, f_empty_in, f_room, f_have, f_empty, f_pop;
  logic [$clog2(`AK_DEPTH+1)-1:0] f_count;  // the queue's occupancy (not used)
  logic unused_count;  // the queue's occupancy is not read
  logic spa_done;  // op_spa's done, before ak_fill holds it for owed frames

  ak_gtap u_gtap (
      .clk,
      .rst_n,
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .u_valid(u_in_valid),
      .u_ready(u_in_ready),
      .u_data (u_in_data),
      .u_last (u_in_last),
      .f_push,
      .f_empty(f_empty_in),
      .f_room
  );

  asp_fifo #(
      .WIDTH(FLAG_W),
      .DEPTH(`AK_DEPTH)
  ) u_owed (
      .clk,
      .rst_n,
      .push_valid(f_push),
      .push_ready(f_room),
      .push_data (f_empty_in),
      .pop_valid (f_have),
      .pop_ready (f_pop),
      .pop_data  (f_empty),
      .count     (f_count)
  );

  op_spa u_spa (
      .clk,
      .rst_n,
      .start,
      .done     (spa_done),
      .cfg_user,
      .cfg_frames,
      .cfg_opnd_base,
      .cfg_opnd_bytes,
      .in_valid (u_in_valid),
      .in_ready (u_in_ready),
      .in_data  (u_in_data),
      .in_last  (u_in_last),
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
      .out_valid(u_out_valid),
      .out_ready(u_out_ready),
      .out_data (u_out_data),
      .out_last (u_out_last)
  );

  ak_fill u_fill (
      .clk,
      .rst_n,
      .f_have,
      .f_empty,
      .f_pop,
      .u_valid(u_out_valid),
      .u_ready(u_out_ready),
      .u_data (u_out_data),
      .u_last (u_out_last),
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .u_done (spa_done),
      .done
  );

  assign unused_count = &{1'b0, f_count};

endmodule
