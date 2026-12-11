// Properties: spa_frames (asp prove spa_frames; live assertions in every simulation)
// prove:      FR_W=2
// prove:      FR_W=2 FLIGHT=1
//
// Two frames never share a bank: while the front holds a frame the back does not, the
// back's bank is the other one (queries in spa_qbuf, scores in spa_scores), also while the
// front is empty; a frame in both registers has one bank, and its thresholds are not
// offered to the scan (k_thr) before its selection is done. FLIGHT = 1: no frame enters
// the front while the back holds another. Assumed (spa_front): f_start in the first cycle
// a frame is held, a held frame stays until f_free and is gone in the cycle after it (FULL
// to WAIT or LAST: the next frame passes through its load, SUM and CHECK first), s1_done
// only for a held frame, a frame starts only with load_ok; k_done only while the back is
// busy (spa_out).
// Covers (2026-11-24, framework 76cee64: assumptions without a cover are not a proof): the
// assumptions admit a frame's start, its selection, its hand-over and both frees, a frame
// in both registers with its thresholds offered, and (FLIGHT = 2) two frames in flight.

`include "params.svh"

module spa_frames_props (
    input logic clk,
    input logic rst_n,
    input logic f_held,
    input logic f_start,
    input logic f_free,
    input logic s1_done,
    input logic k_done,
    input logic k_thr,
    input logic load_ok,
    input logic fpar,
    input logic kpar,
    input logic handed_q,
    input logic kbusy_q,
    input logic s1d_q
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic held_q = 1'b0;  // f_held in the cycle before, after a reset
  logic free_q = 1'b0;  // f_free in the cycle before
  logic ok_q = 1'b0;  // load_ok was high since the front was last empty and ready
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    held_q <= rst_n && f_held;
    free_q <= rst_n && f_free;
    ok_q   <= rst_n && !f_held && (ok_q || load_ok);
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_start : assume (f_start == (f_held && !held_q));
      m_stay : assume (!held_q || f_held || free_q);
      m_gone : assume (!free_q || !f_held);  // added 2026-11-24: without it FLIGHT = 1 failed
      m_s1 : assume (!s1_done || f_held);
      m_load : assume (!f_start || ok_q || load_ok);
      m_kdone : assume (!k_done || kbusy_q);
      a_banks : assert (!(f_held && !handed_q && kbusy_q) || fpar != kpar);
      a_empty : assert (f_held || !kbusy_q || fpar != kpar);
      a_shared : assert (!(f_held && handed_q) || fpar == kpar);
      a_thr : assert (!(f_held && handed_q && k_thr) || s1d_q);
      if (`FLIGHT == 1) begin
        a_one : assert (!(f_held && !handed_q && kbusy_q));
      end
      c_start : cover (f_start);
      c_s1 : cover (s1_done);
      c_free : cover (f_free);
      c_kdone : cover (k_done);
      c_both : cover (f_held && handed_q && kbusy_q);
      c_thr : cover (f_held && handed_q && k_thr && s1d_q);
      c_empty : cover (!f_held && kbusy_q);
      if (`FLIGHT != 1) begin
        c_two : cover (f_held && !handed_q && kbusy_q);
      end
    end
  end

endmodule

bind spa_frames spa_frames_props u_props (.*);
