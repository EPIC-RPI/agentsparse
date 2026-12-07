// Module:     mc_req_dedup
// Function:   A request-slot unit: when cfg bit 0 is set, a transaction to the same
//             address as the one just before it is not fetched again (reuse high), so
//             the return path delivers that beat twice and the DRAM sees one read.
// Golden:     model/slots.py::req_dedup
// Latency:    combinational (one register remembers the previous address)
// Interfaces: in_valid/in_ready/in_addr/in_tag/in_last (transactions from the front
//             end); out_valid/out_ready/out_addr/out_tag/out_last/out_reuse (to the
//             queue); cfg (bit 0: enable), q_count (unused)
// Parameters: TX_AW, TAG_W, CFG_W, QA_W
//
// The smallest "select what is fetched" unit: merging requests, as a request-merging
// stage in a controller front end would, limited to neighbours in arrival order.
`include "mc_params.svh"

module mc_req_dedup (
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

  logic [`MC_TX_AW-1:0] prev_q, prev_d;  // address of the previous transaction passed
  logic have_q, have_d;  // a previous transaction exists
  logic fire;

  assign out_valid = in_valid;
  assign in_ready  = out_ready;
  assign out_addr  = in_addr;
  assign out_tag   = in_tag;
  assign out_last  = in_last;
  assign out_reuse = cfg[0] && have_q && (prev_q == in_addr);
  assign fire      = in_valid && out_ready;
  assign prev_d    = fire ? in_addr : prev_q;
  assign have_d    = have_q || fire;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      prev_q <= '0;
      have_q <= 1'b0;
    end else begin
      prev_q <= prev_d;
      have_q <= have_d;
    end
  end

  // Only cfg bit 0 is read; the queue occupancy is not needed.
  logic unused;
  assign unused = &{1'b0, cfg[`MC_CFG_W-1:1], q_count};

endmodule : mc_req_dedup
