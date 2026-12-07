// Module:     replay_core
// Function:   Dot products of one activation row against cfg_rows weight rows, both held
//             in RAMs the host loads: each cycle one chunk (LANES elements) of the
//             activation row and of one weight row goes through the cell lanes; the row
//             sums (exact at the default ACC_W, else saturating per add) land in the result
//             RAM. Wires replay_ctrl, the RAMs and replay_datapath (lanes and reduction).
// Golden:     model/replay.py::replay_job
// Latency:    cfg_rows * cfg_chunks + RP_PIPE_FIXED + RP_CELL_LATENCY + 1 cycles from the
//             cycle start is high to the cycle done is high (model/replay.py::job_cycles)
// Interfaces: load port [memory]: ld_en, ld_wt, ld_addr, ld_data (no handshake; ld_wt selects
//               the weight RAM, word = one chunk, weight row r chunk c at r*cfg_chunks + c);
//             control [req/resp]: start, busy, done (start and done pulses);
//             config [static]: cfg_chunks, cfg_rows (stable from start to done);
//             result read port [memory]: res_addr -> res_data (1-cycle read; valid after
//               done)
// Parameters: RP_ACT_AW, RP_WT_AW, RP_RES_AW, RP_PIPE_FIXED, RP_CELL_LATENCY
//             (replay_params.svh macros)
`include "replay_params.svh"

module replay_core (
    input logic clk,
    input logic rst_n,

    input logic                       ld_en,
    input logic                       ld_wt,
    input logic [      `RP_WT_AW-1:0] ld_addr,
    input logic [`RP_LANES*`RP_W-1:0] ld_data,

    input  logic                start,
    input  logic [`RP_ACT_AW:0] cfg_chunks,
    input  logic [`RP_RES_AW:0] cfg_rows,
    output logic                busy,
    output logic                done,

    input  logic [`RP_RES_AW-1:0] res_addr,
    output logic [ `RP_ACC_W-1:0] res_data
);

  localparam int WORD_W = `RP_LANES * `RP_W;  // one chunk
  localparam int ACT_AW = `RP_ACT_AW;  // activation RAM address bits
  localparam int WT_AW = `RP_WT_AW;  // weight RAM address bits
  localparam int RES_AW = `RP_RES_AW;  // result RAM address bits

  logic [ACT_AW-1:0] act_addr;
  logic [ WT_AW-1:0] wt_addr;
  logic tag_valid, tag_first, tag_last;
  logic [RES_AW-1:0] tag_row;
  logic [WORD_W-1:0] act_word, wt_word;
  logic res_valid;
  logic [RES_AW-1:0] res_row;
  logic [`RP_ACC_W-1:0] res_sum;

  replay_ctrl u_ctrl (
      .clk(clk),
      .rst_n(rst_n),
      .start(start),
      .cfg_chunks(cfg_chunks),
      .cfg_rows(cfg_rows),
      .busy(busy),
      .done(done),
      .act_addr(act_addr),
      .wt_addr(wt_addr),
      .tag_valid(tag_valid),
      .tag_first(tag_first),
      .tag_last(tag_last),
      .tag_row(tag_row)
  );

  asp_ram_sdp #(
      .AW(ACT_AW),
      .DW(WORD_W)
  ) u_act_ram (
      .clk(clk),
      .wr_en(ld_en && !ld_wt),
      .wr_addr(ld_addr[ACT_AW-1:0]),
      .wr_data(ld_data),
      .rd_addr(act_addr),
      .rd_data(act_word)
  );
  asp_ram_sdp #(
      .AW(WT_AW),
      .DW(WORD_W)
  ) u_wt_ram (
      .clk(clk),
      .wr_en(ld_en && ld_wt),
      .wr_addr(ld_addr),
      .wr_data(ld_data),
      .rd_addr(wt_addr),
      .rd_data(wt_word)
  );

  replay_datapath u_datapath (
      .clk(clk),
      .rst_n(rst_n),
      .in_valid(tag_valid),
      .in_first(tag_first),
      .in_last(tag_last),
      .in_row(tag_row),
      .in_act(act_word),
      .in_wt(wt_word),
      .res_valid(res_valid),
      .res_row(res_row),
      .res_data(res_sum)
  );

  asp_ram_sdp #(
      .AW(RES_AW),
      .DW(`RP_ACC_W)
  ) u_res_ram (
      .clk(clk),
      .wr_en(res_valid),
      .wr_addr(res_row),
      .wr_data(res_sum),
      .rd_addr(res_addr),
      .rd_data(res_data)
  );

endmodule : replay_core
