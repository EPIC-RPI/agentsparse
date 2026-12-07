// Module:     op_seq_regs
// Function:   AXI-Lite registers of the sequencer (window 0xE00..0xEFF, map in
//             model/seq.py): CTRL (START, ABORT), the program's parameters (N_TOKENS,
//             ENTRY, V_INIT, V_STRIDE), the program-store write window, the trace read
//             window and the status, counter and hash read-back.
// Golden:     model/seq.py::RegisterFile
// Latency:    a write takes effect 1 cycle after both AW and W are accepted; a read
//             returns 1 cycle after AR is accepted (a read after a TRACE_DATA read or a
//             TRACE_ADDR write waits one more cycle for the trace memory)
// Interfaces: aw [stream]: s_awvalid, s_awready, s_awaddr;
//             w [stream]: s_wvalid, s_wready, s_wdata, s_wstrb;
//             b [stream]: s_bvalid, s_bready, s_bresp;
//             ar [stream]: s_arvalid, s_arready, s_araddr;
//             r [stream]: s_rvalid, s_rready, s_rdata, s_rresp;
//             control [pulse]: start, abort_cmd;
//             program [level]: n_tokens, entry_pc, v_init, v_stride;
//             store write [memory]: prog_we, prog_waddr, prog_wdata;
//             trace read [memory]: trace_raddr -> trace_rdata (one cycle later);
//             status [level]: busy, done, error, dropped, overrun, code, pc, token,
//               calls, cycles, err_info, trace_count, hash, hash_acc, hash_count
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W (module parameters
//             REC_AW, TAB_AW, TRACE_AW, STORE_AW, N_ENG, WORD, V_W, ERR_W, ENTRY_W)
`include "mp_params.svh"

module op_seq_regs #(
    parameter int unsigned REC_AW   = 9,    // log2 records
    parameter int unsigned TAB_AW   = 10,   // log2 operand-table entries
    parameter int unsigned TRACE_AW = 9,    // log2 trace entries
    parameter int unsigned STORE_AW = 13,   // program store word-address bits
    parameter int unsigned N_ENG    = 0,    // engines in the kernel's array (CAPS)
    parameter int unsigned WORD     = 32,   // register bits (fixed: the AXI-Lite word)
    parameter int unsigned V_W      = 256,  // four 64-bit token values (fixed)
    parameter int unsigned ERR_W    = 4,    // halt code bits
    parameter int unsigned ENTRY_W  = 128   // a trace entry: four words (fixed)
) (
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

    output logic            start,
    output logic            abort_cmd,
    output logic [WORD-1:0] n_tokens,
    output logic [WORD-1:0] entry_pc,
    output logic [ V_W-1:0] v_init,
    output logic [ V_W-1:0] v_stride,

    output logic                prog_we,
    output logic [STORE_AW-1:0] prog_waddr,
    output logic [    WORD-1:0] prog_wdata,
    output logic [TRACE_AW-1:0] trace_raddr,
    input  logic [ ENTRY_W-1:0] trace_rdata,

    input logic              busy,
    input logic              done,
    input logic              error,
    input logic              dropped,
    input logic              overrun,
    input logic [ ERR_W-1:0] code,
    input logic [  REC_AW:0] pc,
    input logic [  WORD-1:0] token,
    input logic [  WORD-1:0] calls,
    input logic [2*WORD-1:0] cycles,
    input logic [  WORD-1:0] err_info,
    input logic [  WORD-1:0] trace_count,
    input logic [  WORD-1:0] hash,
    input logic [  WORD-1:0] hash_acc,
    input logic [  WORD-1:0] hash_count
);

  localparam int unsigned WI_W = 6;  // word index in the window (0xE00 + 4 * index)
  localparam int unsigned N_WI = 2 ** WI_W;
  // word indices (byte offset - 0xE00) / 4, mirrored from model/seq.py
  localparam logic [WI_W-1:0] R_CTRL = 'h00, R_STATUS = 'h01, R_MAGIC = 'h02, R_CAPS = 'h03;
  localparam logic [WI_W-1:0] R_NTOK = 'h04, R_ENTRY = 'h05, R_TOKEN = 'h06, R_CALLS = 'h07;
  localparam logic [WI_W-1:0] R_CYC_LO = 'h08, R_CYC_HI = 'h09, R_INFO = 'h0A;
  localparam logic [WI_W-1:0] R_PADDR = 'h0B, R_PDATA = 'h0C, R_TADDR = 'h0D, R_TDATA = 'h0E;
  localparam logic [WI_W-1:0] R_TCOUNT = 'h0F, R_V0 = 'h10, R_VEND = 'h1F;  // V_INIT, STRIDE
  localparam logic [WI_W-1:0] R_HASH = 'h20, R_ACC = 'h21, R_HCOUNT = 'h22;
  localparam logic [WORD-1:0] MAGIC = 'h4F535131;  // "OSQ1"
  localparam logic [WORD-1:0] CAPS = WORD'(REC_AW | (TAB_AW << 8) | (TRACE_AW << 16)
                                           | (N_ENG << 24));
  localparam int unsigned TA_W = TRACE_AW + 2;  // trace word address: entry, word
  localparam int unsigned CODE_LSB = 8, PC_LSB = 16;  // STATUS fields (model/seq.py)
  localparam int unsigned N_VW = V_W / WORD;  // words of V_INIT (and of V_STRIDE)
  localparam logic [WI_W-1:0] R_VS = R_V0 + WI_W'(N_VW);  // V_STRIDE's first word

  logic aw_got_q, aw_got_d, w_got_q, w_got_d, bvalid_q, bvalid_d, rvalid_q, rvalid_d;
  logic [WI_W-1:0] awaddr_q, awaddr_d, raddr;
  logic [WORD-1:0] wdata_q, wdata_d, rdata_q, rdata_d, rd_word;
  logic [N_WI-1:0][WORD-1:0] rw_q, rw_d;  // N_TOKENS, ENTRY, V_INIT, V_STRIDE by index
  logic [STORE_AW-1:0] paddr_q, paddr_d;
  logic [TA_W-1:0] taddr_q, taddr_d;
  logic start_q, start_d, abort_q, abort_d, we_q, we_d, stall_q, stall_d, do_write, rw_word;
  logic [STORE_AW-1:0] waddr_q, waddr_d;
  logic [WORD-1:0] pdata_q, pdata_d;

  assign s_awready = !aw_got_q;
  assign s_wready = !w_got_q;
  assign s_bvalid = bvalid_q;
  assign s_bresp = '0;
  assign s_arready = (!rvalid_q || s_rready) && !stall_q;
  assign s_rvalid = rvalid_q;
  assign s_rdata = rdata_q;
  assign s_rresp = '0;
  assign do_write = aw_got_q && w_got_q && (!bvalid_q || s_bready);
  assign raddr = s_araddr[WI_W+1:2];
  assign rw_word   = awaddr_q == R_NTOK || awaddr_q == R_ENTRY
                  || (awaddr_q >= R_V0 && awaddr_q <= R_VEND);

  always_comb begin
    aw_got_d = (aw_got_q || s_awvalid) && !do_write;
    w_got_d  = (w_got_q || s_wvalid) && !do_write;
    awaddr_d = (s_awvalid && s_awready) ? s_awaddr[WI_W+1:2] : awaddr_q;
    wdata_d  = (s_wvalid && s_wready) ? s_wdata : wdata_q;
    bvalid_d = do_write || (bvalid_q && !s_bready);
    rw_d     = rw_q;
    paddr_d  = paddr_q;
    taddr_d  = (s_arvalid && s_arready && raddr == R_TDATA) ? taddr_q + TA_W'(1) : taddr_q;
    stall_d  = s_arvalid && s_arready && raddr == R_TDATA;
    start_d  = 1'b0;
    abort_d  = 1'b0;
    we_d     = 1'b0;
    waddr_d  = waddr_q;
    pdata_d  = pdata_q;
    if (do_write && awaddr_q == R_CTRL) begin
      start_d = wdata_q[0] && !busy;
      abort_d = wdata_q[1] && busy;
    end else if (do_write && !busy) begin  // the program is fixed while it runs
      if (rw_word) rw_d[awaddr_q] = wdata_q;
      if (awaddr_q == R_PADDR) paddr_d = wdata_q[STORE_AW-1:0];
      if (awaddr_q == R_TADDR) {taddr_d, stall_d} = {wdata_q[TA_W-1:0], 1'b1};
      if (awaddr_q == R_PDATA) begin
        {we_d, waddr_d, pdata_d} = {1'b1, paddr_q, wdata_q};
        paddr_d = paddr_q + STORE_AW'(1);
      end
    end
  end

  always_comb begin
    unique case (raddr)
      R_STATUS:
      rd_word = WORD'({overrun, dropped, error, done, busy}) | (WORD'(code) << CODE_LSB)
          | (WORD'(pc) << PC_LSB);
      R_MAGIC: rd_word = MAGIC;
      R_CAPS: rd_word = CAPS;
      R_TOKEN: rd_word = token;
      R_CALLS: rd_word = calls;
      R_CYC_LO: rd_word = cycles[WORD-1:0];
      R_CYC_HI: rd_word = cycles[2*WORD-1:WORD];
      R_INFO: rd_word = err_info;
      R_PADDR: rd_word = WORD'(paddr_q);
      R_TADDR: rd_word = WORD'(taddr_q);
      R_TDATA: rd_word = trace_rdata[WORD*taddr_q[1:0]+:WORD];
      R_TCOUNT: rd_word = trace_count;
      R_HASH: rd_word = hash;
      R_ACC: rd_word = hash_acc;
      R_HCOUNT: rd_word = hash_count;
      default: rd_word = rw_q[raddr];  // RW words; 0 elsewhere (never written)
    endcase
    rvalid_d = (s_arvalid && s_arready) || (rvalid_q && !s_rready);
    rdata_d  = (s_arvalid && s_arready) ? rd_word : rdata_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      aw_got_q <= 1'b0;
      w_got_q  <= 1'b0;
      bvalid_q <= 1'b0;
      rvalid_q <= 1'b0;
      awaddr_q <= '0;
      wdata_q  <= '0;
      rdata_q  <= '0;
      rw_q     <= '0;
      paddr_q  <= '0;
      taddr_q  <= '0;
      stall_q  <= 1'b0;
      start_q  <= 1'b0;
      abort_q  <= 1'b0;
      we_q     <= 1'b0;
      waddr_q  <= '0;
      pdata_q  <= '0;
    end else begin
      aw_got_q <= aw_got_d;
      w_got_q  <= w_got_d;
      bvalid_q <= bvalid_d;
      rvalid_q <= rvalid_d;
      awaddr_q <= awaddr_d;
      wdata_q  <= wdata_d;
      rdata_q  <= rdata_d;
      rw_q     <= rw_d;
      paddr_q  <= paddr_d;
      taddr_q  <= taddr_d;
      stall_q  <= stall_d;
      start_q  <= start_d;
      abort_q  <= abort_d;
      we_q     <= we_d;
      waddr_q  <= waddr_d;
      pdata_q  <= pdata_d;
    end
  end

  assign start       = start_q;
  assign abort_cmd   = abort_q;
  assign n_tokens    = rw_q[R_NTOK];
  assign entry_pc    = rw_q[R_ENTRY];
  assign v_init      = rw_q[R_V0+:N_VW];  // V_INIT[i] low, high: words 0x10 + 2i, + 1
  assign v_stride    = rw_q[R_VS+:N_VW];  // V_STRIDE[i]: words 0x18 + 2i, + 1
  assign prog_we     = we_q;
  assign prog_waddr  = waddr_q;
  assign prog_wdata  = pdata_q;
  assign trace_raddr = taddr_q[TA_W-1:2];

  logic unused;
  assign unused = &{1'b0, s_wstrb, s_araddr[`MP_AXIL_ADDR_W-1:WI_W+2], s_araddr[1:0],
                    s_awaddr[`MP_AXIL_ADDR_W-1:WI_W+2], s_awaddr[1:0]};

endmodule : op_seq_regs
