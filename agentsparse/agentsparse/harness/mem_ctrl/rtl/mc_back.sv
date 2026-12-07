// Module:     mc_back
// Function:   The read side: labels each DRAM read beat with its return slot, passes it
//             through the read-data slot, and returns slots to the user in arrival order
//             from the return buffer.
// Golden:     none (structural)
// Latency:    DRAM beat to response: 1 (done) + 1 (retire) + 3 (return path) cycles plus
//             the read slot's own latency, when the beat is the oldest
// Interfaces: rd_fire/rd_slot (RD issued); dram_valid/dram_data (DRAM read data, no
//             back-pressure); slot_cfg; alloc/alloc_tag/alloc_last/alloc_reuse (new
//             request), retire -> rob_tail, rob_room; done_valid/done_slot (to the
//             queue); rsp_valid/rsp_ready/rsp_data/rsp_tag/rsp_last; lost
// Parameters: RA_W, BEAT_W, TAG_W, CFG_W, RD_SLOT
`include "mc_params.svh"

module mc_back (
    input logic clk,
    input logic rst_n,

    input logic                  rd_fire,
    input logic [  `MC_RA_W-1:0] rd_slot,
    input logic                  dram_valid,
    input logic [`MC_BEAT_W-1:0] dram_data,
    input logic [ `MC_CFG_W-1:0] slot_cfg,

    input  logic                 alloc,
    input  logic [`MC_TAG_W-1:0] alloc_tag,
    input  logic                 alloc_last,
    input  logic                 alloc_reuse,
    input  logic                 retire,
    output logic [ `MC_RA_W-1:0] rob_tail,
    output logic                 rob_room,
    output logic                 done_valid,
    output logic [ `MC_RA_W-1:0] done_slot,

    output logic                  rsp_valid,
    input  logic                  rsp_ready,
    output logic [`MC_BEAT_W-1:0] rsp_data,
    output logic [ `MC_TAG_W-1:0] rsp_tag,
    output logic                  rsp_last,
    output logic                  lost
);

  logic beat_valid;
  logic [`MC_BEAT_W-1:0] beat_data, wr_data;
  logic [`MC_RA_W-1:0] beat_slot;

  mc_rd_track u_track (
      .clk,
      .rst_n,
      .rd_fire,
      .rd_slot,
      .dram_valid,
      .dram_data,
      .beat_valid,
      .beat_data,
      .beat_slot,
      .lost
  );

  `MC_RD_SLOT u_rd_slot (
      .clk,
      .rst_n,
      .in_valid (beat_valid),
      .in_data  (beat_data),
      .in_slot  (beat_slot),
      .cfg      (slot_cfg),
      .out_valid(done_valid),
      .out_data (wr_data),
      .out_slot (done_slot)
  );

  mc_return u_return (
      .clk,
      .rst_n,
      .alloc,
      .alloc_tag,
      .alloc_last,
      .alloc_reuse,
      .tail    (rob_tail),
      .room    (rob_room),
      .wr_valid(done_valid),
      .wr_slot (done_slot),
      .wr_data,
      .retire,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last
  );

endmodule : mc_back
