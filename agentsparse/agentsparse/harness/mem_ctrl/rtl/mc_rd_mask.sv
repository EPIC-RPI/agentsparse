// Module:     mc_rd_mask
// Function:   A read-slot unit (precision scaling): clears the K low bits of every
//             16-bit element of each read beat, K = cfg[4:0] (0 keeps the beat, 16 or
//             more clears it), as a unit that keeps only the high-order part of each
//             element would.
// Golden:     model/rd_mask.py::mask_beat
// Latency:    1 cycle (a beat in cycle t leaves in cycle t+1); one beat per cycle
// Interfaces: in_valid/in_data/in_slot (read beats, no back-pressure); cfg (K) ->
//             out_valid/out_data/out_slot (to the return buffer, no handshake)
// Parameters: BEAT_W, RA_W, CFG_W, LANE_W, MASK_K_W
//
// The reference unit of the read-data slot: one register stage, inside the 1-12 cycle
// budget the controller-side codecs of the literature spend (profile section 5).
`include "mc_params.svh"

module mc_rd_mask (
    input logic clk,
    input logic rst_n,

    input logic                  in_valid,
    input logic [`MC_BEAT_W-1:0] in_data,
    input logic [  `MC_RA_W-1:0] in_slot,
    input logic [ `MC_CFG_W-1:0] cfg,

    output logic                  out_valid,
    output logic [`MC_BEAT_W-1:0] out_data,
    output logic [  `MC_RA_W-1:0] out_slot
);

  localparam int unsigned LANES = `MC_BEAT_W / `MC_LANE_W;  // elements per beat

  logic [`MC_MASK_K_W-1:0] k;  // low bits to clear
  logic [  `MC_LANE_W-1:0] keep;  // the bits of an element that are kept
  logic [`MC_BEAT_W-1:0] data_q, data_d;
  logic [`MC_RA_W-1:0] slot_q;
  logic                valid_q;

  always_comb begin
    k    = cfg[`MC_MASK_K_W-1:0];
    keep = (k >= `MC_MASK_K_W'(`MC_LANE_W)) ? '0 : ({`MC_LANE_W{1'b1}} << k);
    for (int l = 0; l < LANES; l++) begin
      data_d[l*`MC_LANE_W+:`MC_LANE_W] = in_data[l*`MC_LANE_W+:`MC_LANE_W] & keep;
    end
  end

  assign out_valid = valid_q;
  assign out_data  = data_q;
  assign out_slot  = slot_q;

  always_ff @(posedge clk) begin
    if (!rst_n) valid_q <= 1'b0;
    else valid_q <= in_valid;
  end

  // Beat payload: only read while out_valid is high, so it needs no reset.
  always_ff @(posedge clk) begin
    data_q <= data_d;
    slot_q <= in_slot;
  end

  // Bits of cfg above K.
  logic unused;
  assign unused = &{1'b0, cfg[`MC_CFG_W-1:`MC_MASK_K_W]};

endmodule : mc_rd_mask
