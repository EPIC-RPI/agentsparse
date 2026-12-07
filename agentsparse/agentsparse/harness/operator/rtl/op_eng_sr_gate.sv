// Module:     op_eng_sr_gate
// Function:   Keeps one engine's read port legal while a soft reset holds its array in
//             reset: a request the engine was showing when the hold began is presented
//             to the adapter until taken (from a copy, so its valid never falls untaken),
//             no new request passes, and every response beat is taken and dropped; it
//             reports the port quiet once nothing is pending, outstanding or arriving.
//             Outside a hold it passes the port through unchanged.
// Golden:     model/soft_reset.py::eng_gate
// Latency:    combinational outside a hold; quiet 1 cycle after the last response beat
// Interfaces: hold [level]: hold (the array's reset, op_soft_reset's unit_rst_n low);
//             u_req [stream]: u_req_valid, u_req_ready, u_req_addr, u_req_beats, u_req_tag
//               (engine side);
//             req [stream]: req_valid, req_ready, req_addr, req_beats, req_tag (adapter);
//             rsp [stream]: rsp_valid, rsp_ready (adapter side; data, tag and last are
//               wired past the gate);
//             u_rsp [stream]: u_rsp_valid, u_rsp_ready (engine side);
//             port [level]: occupancy, arvalid (the adapter's bursts outstanding, its AR);
//             quiet [level]: quiet
// Parameters: ADDR_W, BEATS_W, TAG_W, OCC_W
`include "mp_params.svh"

module op_eng_sr_gate (
    input logic clk,
    input logic rst_n,

    input logic hold,

    input  logic                   u_req_valid,
    output logic                   u_req_ready,
    input  logic [ `MP_ADDR_W-1:0] u_req_addr,
    input  logic [`MP_BEATS_W-1:0] u_req_beats,
    input  logic [  `MP_TAG_W-1:0] u_req_tag,
    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,

    input  logic rsp_valid,
    output logic rsp_ready,
    output logic u_rsp_valid,
    input  logic u_rsp_ready,

    input  logic [`MP_OCC_W-1:0] occupancy,
    input  logic                 arvalid,
    output logic                 quiet
);

  logic pend_q, pend_d;  // a request shown and not yet taken when the hold began
  logic [`MP_ADDR_W-1:0] addr_q, addr_d;  // that request, copied while it is shown
  logic [`MP_BEATS_W-1:0] beats_q, beats_d;
  logic [`MP_TAG_W-1:0] tag_q, tag_d;

  assign req_valid   = hold ? pend_q : u_req_valid;
  assign req_addr    = hold ? addr_q : u_req_addr;
  assign req_beats   = hold ? beats_q : u_req_beats;
  assign req_tag     = hold ? tag_q : u_req_tag;
  assign u_req_ready = req_ready && !hold;
  assign rsp_ready   = hold ? 1'b1 : u_rsp_ready;  // taken and dropped in a hold
  assign u_rsp_valid = rsp_valid && !hold;
  assign quiet       = !pend_q && occupancy == '0 && !arvalid && !rsp_valid;

  always_comb begin
    pend_d  = hold ? (pend_q && !req_ready) : (u_req_valid && !req_ready);
    addr_d  = (!hold && u_req_valid) ? u_req_addr : addr_q;
    beats_d = (!hold && u_req_valid) ? u_req_beats : beats_q;
    tag_d   = (!hold && u_req_valid) ? u_req_tag : tag_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pend_q  <= 1'b0;
      addr_q  <= '0;
      beats_q <= '0;
      tag_q   <= '0;
    end else begin
      pend_q  <= pend_d;
      addr_q  <= addr_d;
      beats_q <= beats_d;
      tag_q   <= tag_d;
    end
  end

endmodule : op_eng_sr_gate
