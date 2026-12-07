// Module:     op_soft_reset
// Function:   Recovers the slot without a bitstream reload: a host write of 1 to
//             SOFT_RESET (model/csr.py, seen on the AXI-Lite handshakes) aborts the call.
//             Its output and requests are cut once none is pending (a request after
//             QUIESCE_MAX cycles, then kept from a copy until taken); the unit is held in
//             reset, its input and responses dropped, each missing output frame filled
//             with one zero beat; done once the ports are quiet. STATUS stays busy.
// Golden:     model/soft_reset.py::soft_reset
// Latency:    request -> unit reset 1 cycle once no request or output transfer is pending
//             (a pending request: at most QUIESCE_MAX cycles);
//             done once the port is quiet and the missing frames are written; unit out of
//             reset 1 cycle later
// Interfaces: lite [level]: s_awvalid, s_awready, s_awaddr, s_wvalid, s_wready, s_wdata,
//             s_bvalid, s_bready (the shell's AXI-Lite slave, observed);
//             call [level]: start, frames, u_done, done, drain_idle, drain_idle_sr,
//             feed_idle, res_occ, res_arvalid;
//             unit [level]: u_start, unit_rst_n, unit_rst_ni (registered: one flop, active
//               low; the unit's reset and its vendored cells', harness/reset.py);
//             in [stream]: in_valid, in_ready (feeder side);
//             u_in [stream]: u_in_valid, u_in_ready (unit side);
//             req [stream]: req_valid, req_ready, req_addr, req_beats, req_tag (adapter
//               side);
//             u_req [stream]: u_req_valid, u_req_ready, u_req_addr, u_req_beats, u_req_tag
//               (unit side);
//             rsp [stream]: rsp_valid, rsp_ready (adapter side);
//             u_rsp [stream]: u_rsp_valid, u_rsp_ready (unit side);
//             out [stream]: out_valid, out_ready, out_data, out_last (drain side);
//             u_out [stream]: u_out_valid, u_out_ready, u_out_data, u_out_last (unit side)
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, FRAMES_W, OCC_W, OUT_W, ADDR_W, BEATS_W, TAG_W
`include "mp_params.svh"
`include "op_params.svh"

module op_soft_reset (
    input logic clk,
    input logic rst_n,

    input logic                       s_awvalid,
    input logic                       s_awready,
    input logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input logic                       s_wvalid,
    input logic                       s_wready,
    input logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input logic                       s_bvalid,
    input logic                       s_bready,

    input  logic                    start,
    input  logic [`OP_FRAMES_W-1:0] frames,
    input  logic                    u_done,
    output logic                    done,
    input  logic                    drain_idle,
    output logic                    drain_idle_sr,
    input  logic                    feed_idle,
    input  logic [   `MP_OCC_W-1:0] res_occ,
    input  logic                    res_arvalid,
    output logic                    u_start,
    output logic                    unit_rst_n,
    output logic                    unit_rst_ni,

    input  logic in_valid,
    output logic in_ready,
    output logic u_in_valid,
    input  logic u_in_ready,
    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,
    input  logic                   u_req_valid,
    output logic                   u_req_ready,
    input  logic [ `MP_ADDR_W-1:0] u_req_addr,
    input  logic [`MP_BEATS_W-1:0] u_req_beats,
    input  logic [  `MP_TAG_W-1:0] u_req_tag,
    input  logic rsp_valid,
    output logic rsp_ready,
    output logic u_rsp_valid,
    input  logic u_rsp_ready,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,
    input  logic                 u_out_valid,
    output logic                 u_out_ready,
    input  logic [`MP_OUT_W-1:0] u_out_data,
    input  logic                 u_out_last
);

  localparam logic [`MP_AXIL_ADDR_W-3:0] SOFT_RESET = 'h06;  // word index (model/csr.py)
  localparam int unsigned QUIESCE_MAX = 256;  // cycles a pending request may hold the cut
  localparam int unsigned WAIT_W = $clog2(QUIESCE_MAX);  // bits of the quiesce count

  typedef enum logic [2:0] {
    IDLE,
    QUIESCE,
    FLUSH,
    ENDCALL,
    RELEASE
  } state_e;

  state_e state_q, state_d;
  logic [`MP_AXIL_ADDR_W-3:0] awaddr_q, awaddr_d;  // the write being taken, as op_csr has it
  logic wbit_q, wbit_d;  // its data bit 0
  logic req_cut_q, req_cut_d, out_cut_q, out_cut_d;  // the unit no longer reaches them
  logic call_q, call_d;  // a call is running (start .. done)
  logic [`OP_FRAMES_W-1:0] seen_q, seen_d, left_q, left_d;  // frames out; fillers left
  logic [WAIT_W-1:0] wait_q, wait_d;  // cycles in QUIESCE
  logic owed_q, owed_d;  // after the cut: the request shown untaken at it, still owed
  localparam int unsigned REQ_W = `MP_ADDR_W + `MP_BEATS_W + `MP_TAG_W;  // a request's bits
  logic [REQ_W-1:0] copy_q, copy_d;  // that request, copied while the unit shows it
  logic do_write, request, quiet, sr, drop, end_call, give_up;

  // op_csr takes a write once it holds both its address and its data (its ready low on
  // both) and the response channel is free: the same condition, from its ports
  assign do_write = !s_awready && !s_wready && (!s_bvalid || s_bready);
  assign request  = do_write && awaddr_q == SOFT_RESET && wbit_q;
  assign quiet    = !owed_q && !res_arvalid && res_occ == '0 && !rsp_valid && feed_idle;
  assign sr       = (state_q != IDLE);
  // the unit is in reset (or just out of it): its input and responses are dropped; before
  // that they pass, so the unit's own stream contracts hold while it still runs
  assign drop     = sr && (state_q != QUIESCE);
  assign end_call = (state_q == ENDCALL);
  assign give_up  = (state_q == QUIESCE) && (wait_q == WAIT_W'(QUIESCE_MAX - 1));

  always_comb begin
    awaddr_d  = (s_awvalid && s_awready) ? s_awaddr[`MP_AXIL_ADDR_W-1:2] : awaddr_q;
    wbit_d    = (s_wvalid && s_wready) ? s_wdata[0] : wbit_q;
    state_d   = state_q;
    req_cut_d = req_cut_q || give_up || (state_q == QUIESCE && (!u_req_valid || req_ready));
    // the output is never given up on: only the drain holds out_ready low, and it drains
    out_cut_d = out_cut_q || (state_q == QUIESCE && (!u_out_valid || out_ready));
    // a request shown and not taken when the cut comes (only by give_up) stays owed
    owed_d    = req_cut_q ? (owed_q && !req_ready) : (u_req_valid && !req_ready);
    copy_d    = (!req_cut_q && u_req_valid) ? {u_req_addr, u_req_beats, u_req_tag} : copy_q;
    wait_d    = (state_q == QUIESCE) ? wait_q + WAIT_W'(1) : '0;
    call_d    = (call_q || start) && !done;
    seen_d    = start ? '0 : seen_q + `OP_FRAMES_W'(out_valid && out_ready && out_last);
    left_d    = left_q;
    case (state_q)
      IDLE: if (request) state_d = QUIESCE;
      QUIESCE:
      if (req_cut_d && out_cut_d) begin
        state_d = FLUSH;
        // the frames the call still owes, counting a frame that ends in this very cycle
        // (seen_d, call_d); none when the unit already gave all of them, or more
        left_d  = (call_d && frames > seen_d) ? frames - seen_d : '0;
      end
      FLUSH: begin
        if (out_valid && out_ready) left_d = left_q - `OP_FRAMES_W'(1);
        if (left_d == '0 && quiet) state_d = ENDCALL;
      end
      ENDCALL: state_d = RELEASE;
      default: begin
        state_d   = IDLE;
        req_cut_d = 1'b0;
        out_cut_d = 1'b0;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q   <= IDLE;
      awaddr_q  <= '0;
      wbit_q    <= 1'b0;
      req_cut_q <= 1'b0;
      out_cut_q <= 1'b0;
      call_q    <= 1'b0;
      seen_q    <= '0;
      left_q    <= '0;
      wait_q    <= '0;
      owed_q    <= 1'b0;
      copy_q    <= '0;
    end else begin
      state_q   <= state_d;
      awaddr_q  <= awaddr_d;
      wbit_q    <= wbit_d;
      req_cut_q <= req_cut_d;
      out_cut_q <= out_cut_d;
      call_q    <= call_d;
      seen_q    <= seen_d;
      left_q    <= left_d;
      wait_q    <= wait_d;
      owed_q    <= owed_d;
      copy_q    <= copy_d;
    end
  end

  // The unit's reset is a register (lint S15: a unit may wire it to a vendored cell's
  // asynchronous reset pin; a gate such as rst_n && !flush could glitch the cell into
  // reset). Taken from the next state, it falls and rises on the edges the state enters and
  // leaves FLUSH / ENDCALL; after the kernel's own reset it rises one cycle after rst_n,
  // while the shell's streams are still idle. unit_rst_ni, the cell reset of
  // harness/reset.py, is the same flop.
  logic unit_rst_q, unit_rst_d;
  assign unit_rst_d = !(state_d == FLUSH || state_d == ENDCALL);
  always_ff @(posedge clk) begin
    if (!rst_n) unit_rst_q <= 1'b0;
    else unit_rst_q <= unit_rst_d;
  end
  assign unit_rst_n    = unit_rst_q;
  assign unit_rst_ni   = unit_rst_q;
  assign u_start       = start && !sr;
  assign done          = u_done || (end_call && call_q);
  assign drain_idle_sr = drain_idle && !sr;  // busy while the slot recovers
  assign in_ready      = drop ? 1'b1 : u_in_ready;  // input taken and dropped
  assign u_in_valid    = in_valid && !drop;
  assign rsp_ready     = drop ? 1'b1 : u_rsp_ready;  // responses taken and dropped
  assign u_rsp_valid   = rsp_valid && !drop;
  assign req_valid     = req_cut_q ? owed_q : u_req_valid;  // after the cut: the copy
  assign {req_addr, req_beats, req_tag} = req_cut_q ? copy_q  // after the cut: the copy
                                                   : {u_req_addr, u_req_beats, u_req_tag};
  assign u_req_ready   = req_ready && !req_cut_q;
  assign out_valid     = out_cut_q ? (state_q == FLUSH && left_q != '0) : u_out_valid;
  assign out_data      = out_cut_q ? '0 : u_out_data;
  assign out_last      = out_cut_q ? 1'b1 : u_out_last;  // a filler beat ends one frame
  assign u_out_ready   = out_ready && !out_cut_q;

  logic unused;
  assign unused = &{1'b0, s_awaddr[1:0], s_wdata[`MP_AXIL_DATA_W-1:1]};

endmodule : op_soft_reset
