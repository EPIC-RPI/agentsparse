// Module:     op_eng_lldispatch
// Function:   The least-loaded frame queue of an engine array (the rotation's option for
//             frames of unequal cost): each input frame goes to an idle engine, the lowest
//             numbered one, which is started for that one frame (its cfg_frames is 1) and
//             is busy until its done. The engine of every frame, in input order, goes to
//             the order queue (asp_fifo) the collector returns frames by, so output frames
//             leave in input order. An engine holds one frame at a time: least loaded is
//             idle. A frame's beats go into the engine's input FIFO (asp_fifo, IBUF
//             beats), so handing it out does not wait for the engine to take them. Every
//             engine must hold the same resident operands (a frame may run on any of them).
// Golden:     model/engines.py::dispatch_least_loaded
// Latency:    a frame's engine is chosen the cycle after the previous frame's last beat
//             (or the engine's done); start 1 cycle later; input beat -> engine beat
//             1 cycle (asp_fifo)
// Interfaces: start [pulse]: start (the call's frame count is taken);
//             frames [level]: frames (the call's cfg_frames);
//             e_start [pulse]: e_start (engine k at bit k, one frame each);
//             e_done [pulse]: e_done (engine k at bit k);
//             in [stream]: in_valid, in_ready, in_data, in_last (the call's frames);
//             e [stream]: e_valid, e_ready, e_data, e_last (engine k at bit/slice k);
//             ord [stream]: ord_valid, ord_ready, ord_id (the engine of each frame);
//             idle [level]: idle (every frame handed out and every engine done);
//             cell reset [level]: rst_ni (registered, active low)
// Parameters: N_ENG (engines, a power of two 1..16), IBUF (input beats buffered per
//             engine, a power of two: one input frame), BEAT_W, FRAMES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_eng_lldispatch #(
    parameter int unsigned N_ENG = 2,  // engines (1, 2, 4, 8 or 16)
    parameter int unsigned IBUF  = 32  // input beats buffered per engine
) (
    input logic clk,
    input logic rst_n,
    input logic rst_ni,

    input  logic                    start,
    input  logic [`OP_FRAMES_W-1:0] frames,
    output logic [       N_ENG-1:0] e_start,
    input  logic [       N_ENG-1:0] e_done,
    output logic                    idle,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    output logic [           N_ENG-1:0] e_valid,
    input  logic [           N_ENG-1:0] e_ready,
    output logic [N_ENG*`MP_BEAT_W-1:0] e_data,
    output logic [           N_ENG-1:0] e_last,

    output logic                                     ord_valid,
    input  logic                                     ord_ready,
    output logic [((N_ENG > 1) ? $clog2(N_ENG) : 1)-1:0] ord_id
);

  localparam int unsigned PTR_W = (N_ENG > 1) ? $clog2(N_ENG) : 1;  // engine id bits
  localparam int unsigned DEPTH = (N_ENG > 1) ? 2 * N_ENG : 2;  // a frame and its tail
  localparam int unsigned CNT_W = $clog2(DEPTH + 1);  // order-queue occupancy bits
  localparam int unsigned FW = `OP_FRAMES_W;  // frame-count bits
  localparam int unsigned MAX_ENG = 16;  // engines an array holds at most (ENG_INFO)

  if (N_ENG < 1 || N_ENG > MAX_ENG || (N_ENG & (N_ENG - 1)) != 0) begin : gen_check_n
    $error("op_eng_lldispatch: N_ENG must be a power of two from 1 to 16");
  end

  typedef struct packed {
    logic                  last;
    logic [`MP_BEAT_W-1:0] data;
  } beat_t;

  logic [N_ENG-1:0] busy_q, busy_d, start_q, start_d, s_ready, s_valid;
  logic [PTR_W-1:0] cur_q, cur_d, pick;
  logic [FW-1:0] left_q, left_d;
  logic active_q, active_d, found, choose, ord_room;
  logic [CNT_W-1:0] ord_count;
  beat_t in_beat;
  beat_t [N_ENG-1:0] e_beat;

  // the lowest idle engine (a priority encoder over the busy flags)
  always_comb begin
    pick  = '0;
    found = 1'b0;
    for (int k = N_ENG - 1; k >= 0; k--) begin
      if (!busy_q[k]) begin
        pick  = PTR_W'(k);
        found = 1'b1;
      end
    end
  end

  // a frame is handed out when none is streaming, frames are left, an engine is idle and
  // the order queue has room (its count, a register: no valid depends on a ready)
  assign choose = !start && !active_q && (left_q != '0) && found &&
      (ord_count != CNT_W'(DEPTH));
  assign in_beat = '{last: in_last, data: in_data};
  assign in_ready = active_q && s_ready[cur_q];

  always_comb begin
    busy_d   = busy_q & ~e_done;
    start_d  = '0;
    cur_d    = cur_q;
    left_d   = left_q;
    active_d = active_q;
    if (in_valid && in_ready && in_last) active_d = 1'b0;
    if (choose) begin
      busy_d[pick]  = 1'b1;
      start_d[pick] = 1'b1;
      cur_d         = pick;
      left_d        = left_q - FW'(1);
      active_d      = 1'b1;
    end
    if (start) begin
      busy_d   = '0;
      left_d   = frames;
      active_d = 1'b0;
    end
    for (int unsigned k = 0; k < N_ENG; k++) begin
      s_valid[k] = in_valid && active_q && (int'(cur_q) == k);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy_q   <= '0;
      start_q  <= '0;
      cur_q    <= '0;
      left_q   <= '0;
      active_q <= 1'b0;
    end else begin
      busy_q   <= busy_d;
      start_q  <= start_d;
      cur_q    <= cur_d;
      left_q   <= left_d;
      active_q <= active_d;
    end
  end

  assign e_start = start_q;

  logic unused;
  assign unused = &{1'b0, ord_room, rst_ni, ibuf_count};
  assign idle = (left_q == '0) && !active_q && !(|busy_q);

  asp_fifo #(
      .WIDTH(PTR_W),
      .DEPTH(DEPTH)
  ) u_order (
      .clk,
      .rst_n,
      .push_valid(choose),
      .push_ready(ord_room),  // the same as the count's room, which choose reads
      .push_data (pick),
      .pop_valid (ord_valid),
      .pop_ready (ord_ready),
      .pop_data  (ord_id),
      .count     (ord_count)
  );

  logic [N_ENG-1:0][$clog2(IBUF+1)-1:0] ibuf_count;  // not read: the FIFOs' occupancy

  for (genvar k = 0; k < N_ENG; k++) begin : gen_eng
    asp_fifo #(
        .WIDTH($bits(beat_t)),
        .DEPTH(IBUF)
    ) u_ibuf (
        .clk,
        .rst_n,
        .push_valid(s_valid[k]),
        .push_ready(s_ready[k]),
        .push_data (in_beat),
        .pop_valid (e_valid[k]),
        .pop_ready (e_ready[k]),
        .pop_data  (e_beat[k]),
        .count     (ibuf_count[k])
    );
    assign e_data[`MP_BEAT_W*k+:`MP_BEAT_W] = e_beat[k].data;
    assign e_last[k] = e_beat[k].last;
  end

endmodule : op_eng_lldispatch
