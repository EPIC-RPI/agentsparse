// Module:     mc_rd_pass
// Function:   The read-slot baseline: every read beat goes from the DRAM side to the
//             return buffer unchanged, in the cycle it arrives.
// Golden:     model/slots.py::rd_pass
// Latency:    combinational (0 cycles)
// Interfaces: in_valid/in_data/in_slot (read beats, no back-pressure); cfg (static per
//             job) -> out_valid/out_data/out_slot (to the return buffer, no handshake)
// Parameters: BEAT_W, RA_W, CFG_W
`include "mc_params.svh"

module mc_rd_pass (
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

  assign out_valid = in_valid;
  assign out_data  = in_data;
  assign out_slot  = in_slot;

  // The slot interface's clock, reset and configuration, unused by the pass-through.
  logic unused;
  assign unused = &{1'b0, clk, rst_n, cfg};

endmodule : mc_rd_pass
