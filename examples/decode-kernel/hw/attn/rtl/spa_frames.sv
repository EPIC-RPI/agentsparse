// Module:     spa_frames
// Function:   Moves frames from the front stage (spa_front's register: the frame's load,
//             R1 and selection) to the back stage (the frame register here: its fetches,
//             the two sides, the output). A frame enters the back stage when that is free,
//             even before its selection ends (its sink waits for its centroids, its scan
//             for its thresholds); it leaves the front when it is in the back and its
//             selection is done. FLIGHT = 2: the next frame loads as soon as the front is
//             free; FLIGHT = 1: only when the back stage is free too (one frame at a time).
// Golden:     model/op_spa.py::frame_stages
// Latency:    k_start 1 cycle after the frame is taken into the back register; f_free in
//             the cycle the frame is in the back and its selection done; idle 1 cycle
//             after the back stage's last output beat (k_done)
// Interfaces: front [level]: f_held, f_ranked, f_frame;
//             start [pulse]: f_start;
//             free [pulse]: f_free;
//             s1 [pulse]: s1_done;
//             cent [level]: c_busy;
//             back [level]: k_frame, k_thr, cent_wait;
//             load [pulse]: k_start;
//             last [pulse]: k_done;
//             control [level]: load_ok, idle, fpar, kpar
// Parameters: FLIGHT
`include "params.svh"

module spa_frames #(
    parameter int unsigned FLIGHT = `FLIGHT,  // frames in flight (1 or 2)
    parameter int unsigned FR_W = 8  // bits of the frame fields the back stage reads (op_spa sets it)
) (
    input logic clk,
    input logic rst_n,

    input  logic            f_held,    // the front register holds a checked frame
    input  logic            f_start,   // that frame's first cycle there (its R1 starts)
    input  logic            f_ranked,  // it has a selection (R1 and the tier thresholds)
    input  logic [FR_W-1:0] f_frame,
    output logic            f_free,    // it leaves the front register
    input  logic            s1_done,   // the front frame's thresholds are ready
    input  logic            c_busy,    // the front frame's centroid fetches are not all issued

    output logic            k_start,    // the back register holds a new frame
    output logic [FR_W-1:0] k_frame,
    output logic            k_thr,      // the back frame's thresholds are ready
    output logic            cent_wait,  // the back frame's centroids are not all issued
    input  logic            k_done,     // the back frame's last output beat

    output logic load_ok,  // spa_front may load the next frame
    output logic idle,     // no frame in either stage
    output logic fpar,     // the front frame's bank (queries, scores)
    output logic kpar      // the back frame's bank
);

  logic handed_q, handed_d;  // the front frame is in the back register too
  logic s1d_q, s1d_d;  // the front frame's selection is done
  logic kbusy_q, kbusy_d, kstart_q, kstart_d, fpar_q, fpar_d, kpar_q, kpar_d, kload;
  logic [FR_W-1:0] k_q, k_d;

  assign kload  = f_held && !handed_q && !kbusy_q;
  assign f_free = f_held && handed_q && s1d_q;

  always_comb begin
    handed_d = handed_q;
    s1d_d    = s1d_q;
    kbusy_d  = kbusy_q;
    fpar_d   = fpar_q;
    kpar_d   = kpar_q;
    k_d      = k_q;
    kstart_d = kload;
    if (f_start) s1d_d = !f_ranked;  // no selection: nothing to wait for
    else if (s1_done) s1d_d = 1'b1;
    if (f_free) begin
      handed_d = 1'b0;
      fpar_d   = !fpar_q;  // the next frame takes the other bank
    end
    if (kload) begin
      handed_d = 1'b1;
      kbusy_d  = 1'b1;
      k_d      = f_frame;
      kpar_d   = fpar_q;
    end else if (k_done) kbusy_d = 1'b0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      handed_q <= 1'b0;
      s1d_q    <= 1'b0;
      kbusy_q  <= 1'b0;
      kstart_q <= 1'b0;
      fpar_q   <= 1'b0;
      kpar_q   <= 1'b0;
      k_q      <= '0;
    end else begin
      handed_q <= handed_d;
      s1d_q    <= s1d_d;
      kbusy_q  <= kbusy_d;
      kstart_q <= kstart_d;
      fpar_q   <= fpar_d;
      kpar_q   <= kpar_d;
      k_q      <= k_d;
    end
  end

  // the back frame is still the front frame while its selection runs
  assign k_thr     = !(f_held && handed_q && !s1d_q);
  assign cent_wait = f_held && handed_q && c_busy;
  assign load_ok   = (FLIGHT > 1) || !kbusy_q;
  assign idle      = !f_held && !kbusy_q;
  assign k_start   = kstart_q;
  assign k_frame   = k_q;
  assign fpar      = fpar_q;
  assign kpar      = kpar_q;

  if (FLIGHT < 1 || FLIGHT > 2) begin : gen_check
    $error("spa_frames: FLIGHT is 1 or 2");
  end

endmodule : spa_frames
