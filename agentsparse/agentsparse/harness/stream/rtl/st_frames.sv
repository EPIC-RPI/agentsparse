// Module:     st_frames
// Function:   Frame bookkeeping of the stream kernel: ends an input frame every
//             frame_beats read beats (and on the job's last beat), counts the unit's
//             output frames to tell the job's final out_last, and re-cuts the unit's OUT_W
//             output into read beats for the kernel, out_last only on the final frame.
// Golden:     model/feed.py::frame_sizes
// Latency:    the re-cut: combinational when serialising or equal, 1 cycle when packing;
//             done 1 cycle after the kernel's out_last handshake
// Interfaces: start (pulse: new job); frame_beats (0 = one frame); b_valid, b_ready, b_last
//             (read beats, observed); b_frame_last (this beat ends a frame); u_out_valid/
//             u_out_ready/u_out_data/u_out_last (unit output); job_last (the unit's word is
//             the job's last); k_valid/k_ready/k_data/k_last (kernel output); done (pulse)
// Parameters: BEAT_W, LEN_W, TBL_DW (memory-path); OUT_W (stream)
`include "mp_params.svh"
`include "st_params.svh"

module st_frames (
    input logic clk,
    input logic rst_n,

    input logic                  start,
    input logic [`MP_TBL_DW-1:0] frame_beats,

    input  logic b_valid,
    input  logic b_ready,
    input  logic b_last,
    output logic b_frame_last,

    input  logic                 u_out_valid,
    output logic                 u_out_ready,
    input  logic [`ST_OUT_W-1:0] u_out_data,
    input  logic                 u_out_last,
    output logic                 job_last,

    output logic                  k_valid,
    input  logic                  k_ready,
    output logic [`MP_BEAT_W-1:0] k_data,
    output logic                  k_last,
    output logic                  done
);

  localparam bit PACKS = `ST_OUT_W < `MP_BEAT_W;  // the re-cut registers the packed beat

  logic [`MP_TBL_DW-1:0] beat_q, beat_d;  // beats of the current input frame so far
  logic [`MP_LEN_W-1:0] fin_q, fin_d;  // input frames ended
  logic [`MP_LEN_W-1:0] fout_q, fout_d;  // output frames ended
  logic in_done_q, in_done_d;  // the job's last beat has been taken
  logic final_q, final_d;  // the job's last unit word has been taken (packing)
  logic done_q, done_d;
  logic b_fire, u_fire, cut_last, in_done_now;
  logic [`MP_LEN_W-1:0] fin_now;

  assign b_fire = b_valid && b_ready;
  assign u_fire = u_out_valid && u_out_ready;
  assign b_frame_last = b_last || (frame_beats != '0 && beat_q == frame_beats - `MP_TBL_DW'(1));
  assign in_done_now = in_done_q || (b_fire && b_last);
  assign fin_now = fin_q + `MP_LEN_W'(b_fire && b_frame_last);
  assign job_last = u_out_last && in_done_now && (fout_q + `MP_LEN_W'(1) == fin_now);
  assign k_last = cut_last && (PACKS ? final_q : job_last);

  always_comb begin
    beat_d    = beat_q;
    fin_d     = fin_now;
    fout_d    = fout_q + `MP_LEN_W'(u_fire && u_out_last);
    in_done_d = in_done_now;
    final_d   = final_q || (u_fire && job_last);
    done_d    = k_valid && k_ready && k_last;
    if (b_fire) beat_d = b_frame_last ? '0 : beat_q + `MP_TBL_DW'(1);
    if (start) begin
      beat_d    = '0;
      fin_d     = '0;
      fout_d    = '0;
      in_done_d = 1'b0;
      final_d   = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      beat_q    <= '0;
      fin_q     <= '0;
      fout_q    <= '0;
      in_done_q <= 1'b0;
      final_q   <= 1'b0;
      done_q    <= 1'b0;
    end else begin
      beat_q    <= beat_d;
      fin_q     <= fin_d;
      fout_q    <= fout_d;
      in_done_q <= in_done_d;
      final_q   <= final_d;
      done_q    <= done_d;
    end
  end

  asp_width #(
      .IN_W (`ST_OUT_W),
      .OUT_W(`MP_BEAT_W)
  ) u_out_cut (
      .clk,
      .rst_n,
      .in_valid (u_out_valid),
      .in_ready (u_out_ready),
      .in_data  (u_out_data),
      .in_last  (u_out_last),
      .out_valid(k_valid),
      .out_ready(k_ready),
      .out_data (k_data),
      .out_last (cut_last)
  );

  assign done = done_q;

endmodule : st_frames
