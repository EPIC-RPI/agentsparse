// Module:     st_source
// Function:   The stream kernel's traffic source: after start it reads the job's frame
//             length and offer pattern from the side table, then passes the read beats on,
//             starting a new offer only in cycles whose pattern bit is set (0 = every
//             cycle); an offer, once made, is held until taken.
// Golden:     model/feed.py::source
// Latency:    combinational on the beats; the table is read in the 2 cycles after start and
//             no beat passes before it is
// Interfaces: start (pulse); tbl_addr -> tbl_data (side table, 1-cycle read); frame_beats
//             (beats per frame, 0 = one frame, stable after loading); b_valid/b_ready/
//             b_data/b_last (read beats in); g_valid/g_ready/g_data/g_last (beats out)
// Parameters: BEAT_W, TBL_AW, TBL_DW, PATTERN_W (memory-path); TBL_FRAME, TBL_PATTERN
`include "mp_params.svh"
`include "st_params.svh"

module st_source (
    input logic clk,
    input logic rst_n,

    input  logic                  start,
    output logic [`MP_TBL_AW-1:0] tbl_addr,
    input  logic [`MP_TBL_DW-1:0] tbl_data,
    output logic [`MP_TBL_DW-1:0] frame_beats,

    input  logic                  b_valid,
    output logic                  b_ready,
    input  logic [`MP_BEAT_W-1:0] b_data,
    input  logic                  b_last,

    output logic                  g_valid,
    input  logic                  g_ready,
    output logic [`MP_BEAT_W-1:0] g_data,
    output logic                  g_last
);

  typedef enum logic [1:0] {
    IDLE,
    FRAME,    // the frame-length word is on tbl_data
    PATTERN,  // the pattern word is on tbl_data
    RUN
  } state_e;

  state_e state_q, state_d;
  logic [`MP_TBL_DW-1:0] frame_q, frame_d;
  logic [`MP_PATTERN_W-1:0] pat_q, pat_d;  // bit 0 = may a new offer start this cycle
  logic held_q, held_d;  // an offer was not taken last cycle: it must stay
  logic open;

  assign tbl_addr = (state_q == FRAME) ? `MP_TBL_AW'(`ST_TBL_PATTERN) : `MP_TBL_AW'(`ST_TBL_FRAME);
  assign open = (state_q == RUN) && (held_q || pat_q[0] || pat_q == '0);
  assign g_valid = b_valid && open;
  assign b_ready = g_ready && open;
  assign g_data = b_data;
  assign g_last = b_last;
  assign frame_beats = frame_q;

  always_comb begin
    state_d = state_q;
    frame_d = frame_q;
    pat_d   = pat_q;
    held_d  = g_valid && !g_ready;
    if (start) begin
      state_d = FRAME;
    end else begin
      unique case (state_q)
        FRAME: begin
          frame_d = tbl_data;
          state_d = PATTERN;
        end
        PATTERN: begin
          pat_d   = `MP_PATTERN_W'(tbl_data);
          state_d = RUN;
        end
        RUN: pat_d = {pat_q[0], pat_q[`MP_PATTERN_W-1:1]};
        default: ;
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      frame_q <= '0;
      pat_q   <= '0;
      held_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      frame_q <= frame_d;
      pat_q   <= pat_d;
      held_q  <= held_d;
    end
  end

endmodule : st_source
