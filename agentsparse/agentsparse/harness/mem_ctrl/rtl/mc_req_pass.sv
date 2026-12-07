// Module:     mc_req_pass
// Function:   The request-slot baseline: passes every transaction from the front end to
//             the request queue unchanged, fetching each (reuse low).
// Golden:     model/slots.py::req_pass
// Latency:    combinational
// Interfaces: in_valid/in_ready/in_addr/in_tag/in_last (transactions from the front
//             end); out_valid/out_ready/out_addr/out_tag/out_last/out_reuse (to the
//             queue); cfg (static per job), q_count (requests held; unused here)
// Parameters: TX_AW, TAG_W, CFG_W, QA_W
`include "mc_params.svh"

module mc_req_pass (
    input logic clk,
    input logic rst_n,

    input  logic                 in_valid,
    output logic                 in_ready,
    input  logic [`MC_TX_AW-1:0] in_addr,
    input  logic [`MC_TAG_W-1:0] in_tag,
    input  logic                 in_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MC_TX_AW-1:0] out_addr,
    output logic [`MC_TAG_W-1:0] out_tag,
    output logic                 out_last,
    output logic                 out_reuse,

    input logic [`MC_CFG_W-1:0] cfg,
    input logic [`MC_QA_W:0] q_count
);

  assign out_valid = in_valid;
  assign in_ready  = out_ready;
  assign out_addr  = in_addr;
  assign out_tag   = in_tag;
  assign out_last  = in_last;
  assign out_reuse = 1'b0;

  // The slot interface's clock, reset and side inputs, unused by the pass-through.
  logic unused;
  assign unused = &{1'b0, clk, rst_n, cfg, q_count};

endmodule : mc_req_pass
