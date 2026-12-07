// Module:     mp_unit_select
// Function:   Connects one of N_UNITS units to the wrapper: the selected unit's outputs
//             pass through, its handshake inputs are forwarded, every other unit sees no
//             start, no ready and no response. An out-of-range select picks unit 0.
// Golden:     model/unit_select.py::select
// Latency:    combinational
// Interfaces: select [static]: sel (stable from start to done);
//             job [req/resp]: start, done (wrapper side);
//             req [stream]: req_*;
//             rsp handshake [stream]: rsp_valid, rsp_ready;
//             out [stream]: out_valid, out_ready, out_data, out_last;
//             table address [level]: tbl_addr;
//             unit jobs [req/resp]: u_start, u_done (per-unit packed vectors, unit k at slice
//               k, as every u_ group);
//             unit req [stream]: u_req_*;
//             unit rsp handshake [stream]: u_rsp_valid, u_rsp_ready;
//             unit out [stream]: u_out_*;
//             unit table address [level]: u_tbl_addr
// Parameters: ADDR_W, BEATS_W, TAG_W, OUT_W, TBL_AW, SEL_W
`include "mp_params.svh"

module mp_unit_select #(
    parameter int unsigned N_UNITS = 1  // units behind the select (1..15: GEOMETRY [23:20])
) (
    input logic [`MP_SEL_W-1:0] sel,

    // wrapper side
    input  logic                   start,
    output logic                   done,
    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,
    input  logic                   rsp_valid,
    output logic                   rsp_ready,
    output logic                   out_valid,
    input  logic                   out_ready,
    output logic [  `MP_OUT_W-1:0] out_data,
    output logic                   out_last,
    output logic [ `MP_TBL_AW-1:0] tbl_addr,

    // unit side, unit k at slice k
    output logic [            N_UNITS-1:0] u_start,
    input  logic [            N_UNITS-1:0] u_done,
    input  logic [            N_UNITS-1:0] u_req_valid,
    output logic [            N_UNITS-1:0] u_req_ready,
    input  logic [ N_UNITS*`MP_ADDR_W-1:0] u_req_addr,
    input  logic [N_UNITS*`MP_BEATS_W-1:0] u_req_beats,
    input  logic [  N_UNITS*`MP_TAG_W-1:0] u_req_tag,
    output logic [            N_UNITS-1:0] u_rsp_valid,
    input  logic [            N_UNITS-1:0] u_rsp_ready,
    input  logic [            N_UNITS-1:0] u_out_valid,
    output logic [            N_UNITS-1:0] u_out_ready,
    input  logic [  N_UNITS*`MP_OUT_W-1:0] u_out_data,
    input  logic [            N_UNITS-1:0] u_out_last,
    input  logic [ N_UNITS*`MP_TBL_AW-1:0] u_tbl_addr
);

  logic [`MP_SEL_W-1:0] s;  // effective select
  logic [  N_UNITS-1:0] one_hot;

  assign s = (int'(sel) < N_UNITS) ? sel : '0;

  always_comb begin
    for (int unsigned k = 0; k < N_UNITS; k++) one_hot[k] = (int'(s) == k);
  end

  assign u_start     = one_hot & {N_UNITS{start}};
  assign u_req_ready = one_hot & {N_UNITS{req_ready}};
  assign u_rsp_valid = one_hot & {N_UNITS{rsp_valid}};
  assign u_out_ready = one_hot & {N_UNITS{out_ready}};

  // AND-OR multiplexer: only the selected unit's slice survives.
  always_comb begin
    done      = 1'b0;
    req_valid = 1'b0;
    req_addr  = '0;
    req_beats = '0;
    req_tag   = '0;
    rsp_ready = 1'b0;
    out_valid = 1'b0;
    out_data  = '0;
    out_last  = 1'b0;
    tbl_addr  = '0;
    for (int unsigned k = 0; k < N_UNITS; k++) begin
      if (one_hot[k]) begin
        done      = u_done[k];
        req_valid = u_req_valid[k];
        req_addr  = u_req_addr[`MP_ADDR_W*k+:`MP_ADDR_W];
        req_beats = u_req_beats[`MP_BEATS_W*k+:`MP_BEATS_W];
        req_tag   = u_req_tag[`MP_TAG_W*k+:`MP_TAG_W];
        rsp_ready = u_rsp_ready[k];
        out_valid = u_out_valid[k];
        out_data  = u_out_data[`MP_OUT_W*k+:`MP_OUT_W];
        out_last  = u_out_last[k];
        tbl_addr  = u_tbl_addr[`MP_TBL_AW*k+:`MP_TBL_AW];
      end
    end
  end

endmodule : mp_unit_select
