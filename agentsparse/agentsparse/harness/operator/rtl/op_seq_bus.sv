// Module:     op_seq_bus
// Function:   The sequencer's AXI-Lite master: one register transaction at a time, taken
//             from the call writer (ex_*, first) or the waiter (wt_*), its response
//             returned to the client that asked.
// Golden:     model/seq.py::bus_transactions
// Latency:    a write: request taken -> AW and W offered 1 cycle later -> response pulse
//             1 cycle after B; a read: AR 1 cycle after the request, response 1 cycle
//             after R
// Interfaces: writer [stream]: ex_valid, ex_ready, ex_write, ex_addr, ex_wdata;
//             waiter [stream]: wt_valid, wt_ready, wt_write, wt_addr, wt_wdata;
//             response [valid-only]: rsp_valid, rsp_owner, rsp_rdata, rsp_err (rsp_owner
//               1: the waiter's);
//             aw [stream]: m_awvalid, m_awready, m_awaddr;
//             w [stream]: m_wvalid, m_wready, m_wdata, m_wstrb;
//             b [stream]: m_bvalid, m_bready, m_bresp;
//             ar [stream]: m_arvalid, m_arready, m_araddr;
//             r [stream]: m_rvalid, m_rready, m_rdata, m_rresp
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W
`include "mp_params.svh"

module op_seq_bus (
    input logic clk,
    input logic rst_n,

    input  logic                       ex_valid,
    output logic                       ex_ready,
    input  logic                       ex_write,
    input  logic [`MP_AXIL_ADDR_W-1:0] ex_addr,
    input  logic [`MP_AXIL_DATA_W-1:0] ex_wdata,
    input  logic                       wt_valid,
    output logic                       wt_ready,
    input  logic                       wt_write,
    input  logic [`MP_AXIL_ADDR_W-1:0] wt_addr,
    input  logic [`MP_AXIL_DATA_W-1:0] wt_wdata,

    output logic                       rsp_valid,
    output logic                       rsp_owner,
    output logic [`MP_AXIL_DATA_W-1:0] rsp_rdata,
    output logic                       rsp_err,

    output logic                       m_awvalid,
    input  logic                       m_awready,
    output logic [`MP_AXIL_ADDR_W-1:0] m_awaddr,
    output logic                       m_wvalid,
    input  logic                       m_wready,
    output logic [`MP_AXIL_DATA_W-1:0] m_wdata,
    output logic [`MP_AXIL_STRB_W-1:0] m_wstrb,
    input  logic                       m_bvalid,
    output logic                       m_bready,
    input  logic [ `MP_AXI_RESP_W-1:0] m_bresp,
    output logic                       m_arvalid,
    input  logic                       m_arready,
    output logic [`MP_AXIL_ADDR_W-1:0] m_araddr,
    input  logic                       m_rvalid,
    output logic                       m_rready,
    input  logic [`MP_AXIL_DATA_W-1:0] m_rdata,
    input  logic [ `MP_AXI_RESP_W-1:0] m_rresp
);

  typedef enum logic [2:0] {
    S_IDLE,
    S_WRITE,  // AW and W offered until each is taken
    S_BRESP,  // waiting for the write response
    S_READ,   // AR offered until taken
    S_RRESP   // waiting for the read data
  } state_e;

  state_e state_q, state_d;
  logic owner_q, owner_d, aw_done_q, aw_done_d, w_done_q, w_done_d;
  logic rsp_valid_q, rsp_valid_d, rsp_err_q, rsp_err_d, rsp_owner_q, rsp_owner_d;
  logic [`MP_AXIL_ADDR_W-1:0] addr_q, addr_d;
  logic [`MP_AXIL_DATA_W-1:0] wdata_q, wdata_d, rdata_q, rdata_d;
  logic take_ex, take_wt;

  assign ex_ready  = state_q == S_IDLE;
  assign wt_ready  = state_q == S_IDLE && !ex_valid;  // the writer goes first
  assign take_ex   = ex_valid && ex_ready;
  assign take_wt   = wt_valid && wt_ready;
  assign m_awvalid = state_q == S_WRITE && !aw_done_q;
  assign m_wvalid  = state_q == S_WRITE && !w_done_q;
  assign m_awaddr  = addr_q;
  assign m_araddr  = addr_q;
  assign m_wdata   = wdata_q;
  assign m_wstrb   = '1;  // full-word writes only (op_csr ignores the strobes)
  assign m_bready  = state_q == S_BRESP;
  assign m_arvalid = state_q == S_READ;
  assign m_rready  = state_q == S_RRESP;
  assign rsp_valid = rsp_valid_q;
  assign rsp_owner = rsp_owner_q;
  assign rsp_rdata = rdata_q;
  assign rsp_err   = rsp_err_q;

  always_comb begin
    state_d     = state_q;
    owner_d     = owner_q;
    addr_d      = addr_q;
    wdata_d     = wdata_q;
    aw_done_d   = aw_done_q || (m_awvalid && m_awready);
    w_done_d    = w_done_q || (m_wvalid && m_wready);
    rsp_valid_d = 1'b0;
    rsp_err_d   = rsp_err_q;
    rsp_owner_d = rsp_owner_q;
    rdata_d     = rdata_q;
    unique case (state_q)
      S_IDLE: begin
        aw_done_d = 1'b0;
        w_done_d  = 1'b0;
        if (take_ex || take_wt) begin
          owner_d = take_wt;
          addr_d  = take_ex ? ex_addr : wt_addr;
          wdata_d = take_ex ? ex_wdata : wt_wdata;
          state_d = (take_ex ? ex_write : wt_write) ? S_WRITE : S_READ;
        end
      end
      S_WRITE: if (aw_done_d && w_done_d) state_d = S_BRESP;
      S_BRESP:
      if (m_bvalid) begin
        state_d     = S_IDLE;
        rsp_valid_d = 1'b1;
        rsp_err_d   = m_bresp != '0;
        rsp_owner_d = owner_q;
        rdata_d     = '0;
      end
      S_READ:  if (m_arready) state_d = S_RRESP;
      S_RRESP:
      if (m_rvalid) begin
        state_d     = S_IDLE;
        rsp_valid_d = 1'b1;
        rsp_err_d   = m_rresp != '0;
        rsp_owner_d = owner_q;
        rdata_d     = m_rdata;
      end
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q     <= S_IDLE;
      owner_q     <= 1'b0;
      aw_done_q   <= 1'b0;
      w_done_q    <= 1'b0;
      rsp_valid_q <= 1'b0;
      rsp_err_q   <= 1'b0;
      rsp_owner_q <= 1'b0;
      addr_q      <= '0;
      wdata_q     <= '0;
      rdata_q     <= '0;
    end else begin
      state_q     <= state_d;
      owner_q     <= owner_d;
      aw_done_q   <= aw_done_d;
      w_done_q    <= w_done_d;
      rsp_valid_q <= rsp_valid_d;
      rsp_err_q   <= rsp_err_d;
      rsp_owner_q <= rsp_owner_d;
      addr_q      <= addr_d;
      wdata_q     <= wdata_d;
      rdata_q     <= rdata_d;
    end
  end

endmodule : op_seq_bus
