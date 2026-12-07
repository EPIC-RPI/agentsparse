// Module:     op_eng_dispatch
// Function:   The frame queue of an engine array: hands the call's input frames to N_ENG
//             engines in rotation (frame f to engine f mod N_ENG; the rotation restarts
//             at every start) through one spill register per engine, and gives engine k
//             its frame count, frames / N_ENG plus one when k < frames mod N_ENG.
// Golden:     model/engines.py::dispatch
// Latency:    input beat -> engine beat 1 cycle (spill register); frame counts follow
//             the frames input 1 cycle later (registered; the register map is written
//             long before START)
// Interfaces: start [pulse]: start (the rotation restarts at engine 0);
//             frames [level]: frames (the call's cfg_frames);
//             e_frames [level]: e_frames (engine k's cfg_frames at slice k);
//             in [stream]: in_valid, in_ready, in_data, in_last (the call's frames);
//             e [stream]: e_valid, e_ready, e_data, e_last (engine k at bit/slice k);
//             cell reset [level]: rst_ni (registered, active low)
// Parameters: N_ENG (engines, a power of two 1..32), BEAT_W, FRAMES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_eng_dispatch #(
    parameter int unsigned N_ENG = 2  // engines (1, 2, 4, 8, 16 or 32)
) (
    input logic clk,
    input logic rst_n,
    input logic rst_ni,

    input  logic                           start,
    input  logic [       `OP_FRAMES_W-1:0] frames,
    output logic [N_ENG*`OP_FRAMES_W-1:0] e_frames,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    output logic [      N_ENG-1:0] e_valid,
    input  logic [      N_ENG-1:0] e_ready,
    output logic [N_ENG*`MP_BEAT_W-1:0] e_data,
    output logic [      N_ENG-1:0] e_last
);

  localparam int unsigned LOG2 = $clog2(N_ENG);
  localparam int unsigned PTR_W = (LOG2 > 0) ? LOG2 : 1;
  localparam int unsigned FW = `OP_FRAMES_W;

  if (N_ENG < 1 || N_ENG > 32 || (N_ENG & (N_ENG - 1)) != 0) begin : gen_check_n
    $error("op_eng_dispatch: N_ENG must be a power of two from 1 to 32");
  end

  typedef struct packed {
    logic                  last;
    logic [`MP_BEAT_W-1:0] data;
  } beat_t;

  logic [PTR_W-1:0] ptr_q, ptr_d;
  logic [N_ENG-1:0] s_ready, s_valid;
  logic [N_ENG*FW-1:0] frames_q, frames_d;
  beat_t in_beat;
  beat_t [N_ENG-1:0] e_beat;

  assign in_beat = '{last: in_last, data: in_data};
  assign in_ready = s_ready[ptr_q];

  // frame counts: frames = share * N_ENG + extra; engines below extra take one more
  if (LOG2 > 0) begin : gen_share
    logic [FW-1:0] share, extra;
    assign share = frames >> LOG2;
    assign extra = frames & FW'(N_ENG - 1);
    for (genvar k = 0; k < N_ENG; k++) begin : gen_k
      assign frames_d[FW*k+:FW] = share + FW'(FW'(k) < extra);
    end
  end else begin : gen_one
    assign frames_d = frames;
  end

  always_comb begin
    ptr_d = ptr_q;
    if (in_valid && in_ready && in_last) ptr_d = (LOG2 > 0) ? PTR_W'(ptr_q + 1'b1) : '0;
    if (start) ptr_d = '0;
    for (int unsigned k = 0; k < N_ENG; k++) s_valid[k] = in_valid && (int'(ptr_q) == k);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ptr_q    <= '0;
      frames_q <= '0;
    end else begin
      ptr_q    <= ptr_d;
      frames_q <= frames_d;
    end
  end

  assign e_frames = frames_q;

  for (genvar k = 0; k < N_ENG; k++) begin : gen_eng
    spill_register #(
        .T(beat_t)
    ) u_spill (
        .clk_i  (clk),
        .rst_ni (rst_ni),
        .valid_i(s_valid[k]),
        .ready_o(s_ready[k]),
        .data_i (in_beat),
        .valid_o(e_valid[k]),
        .ready_i(e_ready[k]),
        .data_o (e_beat[k])
    );
    assign e_data[`MP_BEAT_W*k+:`MP_BEAT_W] = e_beat[k].data;
    assign e_last[k] = e_beat[k].last;
  end

endmodule : op_eng_dispatch
