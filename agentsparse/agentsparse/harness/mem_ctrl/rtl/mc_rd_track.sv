// Module:     mc_rd_track
// Function:   Remembers the queue entry of every RD issued, in issue order, and labels
//             each read beat the DRAM returns with its entry (the DRAM returns data in
//             command order, a fixed latency after each RD).
// Golden:     model/rdpath.py::track
// Latency:    combinational (a beat leaves in the cycle it arrives)
// Interfaces: rd_fire/rd_slot (RD issued for an entry, no handshake); dram_valid/
//             dram_data (read data from the DRAM, no back-pressure) -> beat_valid/
//             beat_data/beat_slot (no handshake), lost (a beat arrived with no RD out)
// Parameters: QUEUE_DEPTH, RA_W, BEAT_W
//
// Design follows the in-flight read tracking of open controllers (LiteDRAM, UberDDR3:
// read data come back in command order after the PHY's fixed read latency), so the
// controller need not know the latency itself.
`include "mc_params.svh"

module mc_rd_track (
    input logic clk,
    input logic rst_n,

    input logic                rd_fire,
    input logic [`MC_RA_W-1:0] rd_slot,

    input logic                  dram_valid,
    input logic [`MC_BEAT_W-1:0] dram_data,

    output logic                  beat_valid,
    output logic [`MC_BEAT_W-1:0] beat_data,
    output logic [  `MC_RA_W-1:0] beat_slot,
    output logic                  lost
);

  logic pend_valid, push_ready;
  logic [$clog2(`MC_QUEUE_DEPTH+1)-1:0] pend_count;

  // At most QUEUE_DEPTH reads are out (one per entry), so the FIFO never fills.
  asp_fifo #(
      .WIDTH(`MC_RA_W),
      .DEPTH(`MC_QUEUE_DEPTH)
  ) u_pending (
      .clk,
      .rst_n,
      .push_valid(rd_fire),
      .push_ready,
      .push_data (rd_slot),
      .pop_valid (pend_valid),
      .pop_ready (dram_valid),
      .pop_data  (beat_slot),
      .count     (pend_count)
  );

  assign beat_valid = dram_valid && pend_valid;
  assign beat_data  = dram_data;
  assign lost       = dram_valid && !pend_valid;

  // The FIFO cannot fill (see above); its ready and count are not needed.
  logic unused;
  assign unused = &{1'b0, push_ready, pend_count};

endmodule : mc_rd_track
