// Module:     replay_ctrl
// Function:   Job sequencer of the replay core: on start, issues every chunk of every weight
//             row, one per cycle, as RAM read addresses, and the chunk's tag one cycle later
//             (aligned with the RAM outputs); then drains the pipeline and pulses done.
// Golden:     model/replay.py::schedule
// Latency:    first address 1 cycle after start; done cfg_rows * cfg_chunks + RP_PIPE_FIXED +
//             RP_CELL_LATENCY + 1 cycles after the start cycle (model/replay.py::job_cycles)
// Interfaces: control [req/resp]: start, busy, done (start and done pulses);
//             config [static]: cfg_chunks, cfg_rows (stable from start to done);
//             RAM read addresses [memory]: act_addr, wt_addr (no handshake);
//             tag [valid-only]: tag_valid, tag_first, tag_last, tag_row (one cycle after the
//               address)
// Parameters: RP_ACT_AW, RP_WT_AW, RP_RES_AW, RP_PIPE_FIXED, RP_CELL_LATENCY
//             (replay_params.svh macros)
`include "replay_params.svh"

module replay_ctrl (
    input logic clk,
    input logic rst_n,

    input  logic                start,
    input  logic [`RP_ACT_AW:0] cfg_chunks,
    input  logic [`RP_RES_AW:0] cfg_rows,
    output logic                busy,
    output logic                done,

    output logic [`RP_ACT_AW-1:0] act_addr,
    output logic [ `RP_WT_AW-1:0] wt_addr,

    output logic                  tag_valid,
    output logic                  tag_first,
    output logic                  tag_last,
    output logic [`RP_RES_AW-1:0] tag_row
);

  localparam int ACT_AW = `RP_ACT_AW;  // chunk counter bits
  localparam int WT_AW = `RP_WT_AW;  // weight word counter bits
  localparam int RES_AW = `RP_RES_AW;  // row counter bits
  // Cycles from leaving RUN to the last result being in the result RAM (config.py).
  localparam int DRAIN_LEN = `RP_PIPE_FIXED + `RP_CELL_LATENCY;
  localparam int DRAIN_W = $clog2(DRAIN_LEN + 1);  // drain counter bits

  typedef enum logic [1:0] {
    IDLE,
    RUN,
    DRAIN
  } state_e;

  state_e state_q, state_d;
  logic [ACT_AW-1:0] chunk_q, chunk_d;  // chunk issued this cycle
  logic [RES_AW-1:0] row_q, row_d;  // weight row issued this cycle
  logic [WT_AW-1:0] waddr_q, waddr_d;  // weight word issued this cycle
  logic [DRAIN_W-1:0] drain_q, drain_d;  // cycles left in DRAIN
  logic last_chunk, last_row;
  logic tag_valid_q, tag_valid_d, tag_first_q, tag_first_d, tag_last_q, tag_last_d;
  logic [RES_AW-1:0] tag_row_q, tag_row_d;

  always_comb begin
    last_chunk = {1'b0, chunk_q} == cfg_chunks - 1'b1;
    last_row   = {1'b0, row_q} == cfg_rows - 1'b1;
    state_d    = state_q;
    chunk_d    = chunk_q;
    row_d      = row_q;
    waddr_d    = waddr_q;
    drain_d    = drain_q;
    unique case (state_q)
      IDLE: begin
        chunk_d = '0;
        row_d   = '0;
        waddr_d = '0;
        if (start) state_d = RUN;
      end
      RUN: begin
        waddr_d = waddr_q + 1'b1;
        chunk_d = last_chunk ? '0 : chunk_q + 1'b1;
        if (last_chunk) row_d = row_q + 1'b1;
        if (last_chunk && last_row) begin
          state_d = DRAIN;
          drain_d = DRAIN_W'(DRAIN_LEN);
        end
      end
      DRAIN: begin
        if (drain_q == '0) state_d = IDLE;
        else drain_d = drain_q - 1'b1;
      end
      default: state_d = IDLE;
    endcase
    tag_valid_d = state_q == RUN;
    tag_first_d = chunk_q == '0;
    tag_last_d  = last_chunk;
    tag_row_d   = row_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q     <= IDLE;
      tag_valid_q <= 1'b0;
    end else begin
      state_q     <= state_d;
      tag_valid_q <= tag_valid_d;
    end
  end

  always_ff @(posedge clk) begin
    chunk_q     <= chunk_d;
    row_q       <= row_d;
    waddr_q     <= waddr_d;
    drain_q     <= drain_d;
    tag_first_q <= tag_first_d;
    tag_last_q  <= tag_last_d;
    tag_row_q   <= tag_row_d;
  end

  assign busy      = state_q != IDLE;
  assign done      = state_q == DRAIN && drain_q == '0;
  assign act_addr  = chunk_q;
  assign wt_addr   = waddr_q;
  assign tag_valid = tag_valid_q;
  assign tag_first = tag_first_q;
  assign tag_last  = tag_last_q;
  assign tag_row   = tag_row_q;

endmodule : replay_ctrl
