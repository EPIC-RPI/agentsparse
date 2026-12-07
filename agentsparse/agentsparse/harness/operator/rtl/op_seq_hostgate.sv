// Module:     op_seq_hostgate
// Function:   Between the host's AXI-Lite port and the kernel's register bus: while the
//             sequencer runs, a host write to the shell (any offset outside the
//             sequencer's window 0xE00..0xEFF, SOFT_RESET aside) is answered OKAY and
//             dropped, with a pulse on dropped; every other write and every read passes.
// Golden:     model/seq.py::gate
// Latency:    a write: AW decided 1 cycle after it is offered, then passed (or taken);
//             W passes once its AW is through; reads combinational
// Interfaces: aw in [stream]: s_awvalid, s_awready, s_awaddr;
//             w in [stream]: s_wvalid, s_wready, s_wdata, s_wstrb;
//             b in [stream]: s_bvalid, s_bready, s_bresp;
//             ar in [stream]: s_arvalid, s_arready, s_araddr;
//             r in [stream]: s_rvalid, s_rready, s_rdata, s_rresp;
//             aw out [stream]: m_awvalid, m_awready, m_awaddr;
//             w out [stream]: m_wvalid, m_wready, m_wdata, m_wstrb;
//             b out [stream]: m_bvalid, m_bready, m_bresp;
//             ar out [stream]: m_arvalid, m_arready, m_araddr;
//             r out [stream]: m_rvalid, m_rready, m_rdata, m_rresp;
//             sequencer [level]: busy; drop [pulse]: dropped
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W
`include "mp_params.svh"

module op_seq_hostgate (
    input logic clk,
    input logic rst_n,

    input  logic                       s_awvalid,
    output logic                       s_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input  logic                       s_wvalid,
    output logic                       s_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input  logic [`MP_AXIL_STRB_W-1:0] s_wstrb,
    output logic                       s_bvalid,
    input  logic                       s_bready,
    output logic [ `MP_AXI_RESP_W-1:0] s_bresp,
    input  logic                       s_arvalid,
    output logic                       s_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_araddr,
    output logic                       s_rvalid,
    input  logic                       s_rready,
    output logic [`MP_AXIL_DATA_W-1:0] s_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] s_rresp,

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
    input  logic [ `MP_AXI_RESP_W-1:0] m_rresp,

    input  logic busy,
    output logic dropped
);

  // the sequencer's window: byte offsets 0xE00..0xEFF (model/seq.py SEQ_BASE, SEQ_END);
  // SOFT_RESET (model/csr.py) always passes, so the host can stop a running call
  localparam logic [`MP_AXIL_ADDR_W-1:0] SEQ_BASE = 'hE00, SEQ_END = 'hF00;
  localparam logic [`MP_AXIL_ADDR_W-1:0] SOFT_RESET = 'h018;

  typedef enum logic [2:0] {
    S_IDLE,  // no write in progress: an offered AW is decided
    S_PASS_AW,  // AW forwarded until taken downstream
    S_PASS_W,  // W and B pass between the two sides
    S_DROP_AW,  // the dropped write's AW is taken here
    S_DROP_W,  // the dropped write's W is taken here
    S_DROP_B  // and answered OKAY here
  } state_e;

  state_e state_q, state_d;
  logic in_window, drop_now, dropped_q, dropped_d;

  assign in_window = s_awaddr >= SEQ_BASE && s_awaddr < SEQ_END;
  assign drop_now  = busy && !in_window && s_awaddr != SOFT_RESET;

  assign m_awvalid = state_q == S_PASS_AW && s_awvalid;
  assign m_awaddr  = s_awaddr;
  assign s_awready = (state_q == S_PASS_AW && m_awready) || state_q == S_DROP_AW;
  assign m_wvalid  = state_q == S_PASS_W && s_wvalid;
  assign m_wdata   = s_wdata;
  assign m_wstrb   = s_wstrb;
  assign s_wready  = (state_q == S_PASS_W && m_wready) || state_q == S_DROP_W;
  assign s_bvalid  = (state_q == S_PASS_W && m_bvalid) || state_q == S_DROP_B;
  assign s_bresp   = state_q == S_PASS_W ? m_bresp : '0;
  assign m_bready  = state_q == S_PASS_W && s_bready;
  assign m_arvalid = s_arvalid;
  assign m_araddr  = s_araddr;
  assign s_arready = m_arready;
  assign s_rvalid  = m_rvalid;
  assign s_rdata   = m_rdata;
  assign s_rresp   = m_rresp;
  assign m_rready  = s_rready;
  assign dropped   = dropped_q;

  always_comb begin
    state_d   = state_q;
    dropped_d = 1'b0;
    unique case (state_q)
      S_IDLE:
      if (s_awvalid) begin
        state_d   = drop_now ? S_DROP_AW : S_PASS_AW;
        dropped_d = drop_now;
      end
      S_PASS_AW: if (m_awvalid && m_awready) state_d = S_PASS_W;
      S_PASS_W:  if (m_bvalid && s_bready) state_d = S_IDLE;
      S_DROP_AW: state_d = S_DROP_W;
      S_DROP_W:  if (s_wvalid) state_d = S_DROP_B;
      S_DROP_B:  if (s_bready) state_d = S_IDLE;
      default:   state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q   <= S_IDLE;
      dropped_q <= 1'b0;
    end else begin
      state_q   <= state_d;
      dropped_q <= dropped_d;
    end
  end

endmodule : op_seq_hostgate
