// Module:     op_seq
// Function:   The on-card call sequencer (asp deploy build --sequencer): its registers
//             (op_seq_regs), the program store and the trace (asp_ram_sdp), the record
//             fetch (op_seq_fetch), the program counter (op_seq_step), the token values
//             (op_seq_tokens), the compare (op_seq_compare) into the register shadow
//             (op_seq_shadow), the issue (op_seq_issue), the compare ahead of the next
//             record while a call runs (op_seq_ahead), the call waiter (op_seq_wait), its
//             AXI-Lite master (op_seq_bus) and the trace (op_seq_trace).
// Golden:     none (structural)
// Latency:    as op_seq_step per record
// Interfaces: aw [stream]: s_awvalid, s_awready, s_awaddr;
//             w [stream]: s_wvalid, s_wready, s_wdata, s_wstrb;
//             b [stream]: s_bvalid, s_bready, s_bresp;
//             ar [stream]: s_arvalid, s_arready, s_araddr;
//             r [stream]: s_rvalid, s_rready, s_rdata, s_rresp;
//             aw out [stream]: m_awvalid, m_awready, m_awaddr;
//             w out [stream]: m_wvalid, m_wready, m_wdata, m_wstrb;
//             b out [stream]: m_bvalid, m_bready, m_bresp;
//             ar out [stream]: m_arvalid, m_arready, m_araddr;
//             r out [stream]: m_rvalid, m_rready, m_rdata, m_rresp;
//             gate [level]: busy; host drop [pulse]: host_drop;
//             hashes [level]: hash, hash_acc, hash_count, overrun
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W (module parameters
//             REC_AW, TAB_AW, TRACE_AW, N_ENG, N_UNITS)
`include "mp_params.svh"
`include "op_params.svh"

module op_seq #(
    parameter int unsigned REC_AW   = 9,   // log2 records (model/seq.py SEQ_REC_AW)
    parameter int unsigned TAB_AW   = 10,  // log2 operand-table entries (SEQ_TAB_AW)
    parameter int unsigned TRACE_AW = 9,   // log2 trace entries (SEQ_TRACE_AW)
    parameter int unsigned N_ENG    = 0,   // engines in the kernel's array
    parameter int unsigned N_UNITS  = 3    // units behind the unit select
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

    output logic                       busy,
    input  logic                       host_drop,
    input  logic [`MP_AXIL_DATA_W-1:0] hash,
    input  logic [`MP_AXIL_DATA_W-1:0] hash_acc,
    input  logic [`MP_AXIL_DATA_W-1:0] hash_count,
    input  logic                       overrun
);

  localparam int unsigned WORD = 32;  // record, register and trace word bits (model/seq.py)
  localparam int unsigned REC_W = 256, V_W = 256, ENTRY_W = 128;  // record, V[0..3], trace
  localparam int unsigned ERR_W = 4, UNIT_W = 4, UNIT_LSB = 4;  // halt code bits; unit index bits
  localparam int unsigned HEAD_W = 8;  // record word 0 [7:0]: opcode and unit
  localparam int unsigned TABLE_WORD0 = 8 * 2 ** REC_AW;  // model/seq.py::table_word0
  localparam int unsigned STORE_AW = $clog2(TABLE_WORD0 + 4 * 2 ** TAB_AW);
  localparam int unsigned EXP_LSB = 7 * WORD;  // record word 7: the expected RESULT bytes
  localparam int unsigned WD_LSB = 24, WD_W = 6;  // record word 0 [29:24]: watchdog log2
  localparam int unsigned N_SH = 7 + 3 * `OP_N_OPND + 9 * N_ENG;  // configuration words
  localparam int unsigned SH_AW = $clog2(N_SH);  // shadow index bits

  logic start, abort_cmd, fe_go, fe_done, run_start, tok_step;
  logic st_fe_go, la_fe_go, la_fe_sel, la_take, la_busy, la_prepared;
  logic cmp_go, st_cmp_go, la_cmp_go, cmp_busy, cmp_done_valid, is_go, is_done_valid;
  logic is_started, sh_set, sh_held, sh_pending, sh_taken, sh_forget;
  logic wt_go, wt_abort, wt_done_valid, tr_valid, tr_written;
  logic prog_we, trace_we, done, error, dropped;
  logic ex_valid, ex_ready, ex_write, wt_valid, wt_ready, wt_write;
  logic rsp_valid, rsp_owner, rsp_err;
  logic [`MP_AXIL_ADDR_W-1:0] ex_addr, wt_addr;
  logic [`MP_AXIL_DATA_W-1:0] ex_wdata, wt_wdata, rsp_rdata;
  logic [WORD-1:0] n_tokens, entry_pc, t, calls, err_info, wt_done_info, tr_call;
  logic [WORD-1:0] prog_wdata, rd_data, trace_count;
  logic [ERR_W-1:0] cmp_done_err, is_done_err, la_err, wt_done_err, tr_err, code;
  logic [STORE_AW-1:0] prog_waddr, rd_addr, fe_addr, cmp_tab_addr;
  logic [REC_AW-1:0] la_fe_idx, fe_idx;
  logic [SH_AW-1:0] sh_idx;
  logic [`MP_AXIL_ADDR_W-1:0] sh_off, sh_rd_off;
  logic [WORD-1:0] sh_wval, sh_rd_val;
  logic [TRACE_AW-1:0] trace_waddr, trace_raddr;
  logic [ENTRY_W-1:0] trace_wdata, trace_rdata;
  logic [REC_W-1:0] rec;
  logic [V_W-1:0] v_init, v_stride, v;
  logic [  REC_AW:0] pc;
  logic [2*WORD-1:0] cycles;

  op_seq_regs #(
      .REC_AW  (REC_AW),
      .TAB_AW  (TAB_AW),
      .TRACE_AW(TRACE_AW),
      .STORE_AW(STORE_AW),
      .N_ENG   (N_ENG)
  ) u_regs (
      .clk,
      .rst_n,
      .s_awvalid,
      .s_awready,
      .s_awaddr,
      .s_wvalid,
      .s_wready,
      .s_wdata,
      .s_wstrb,
      .s_bvalid,
      .s_bready,
      .s_bresp,
      .s_arvalid,
      .s_arready,
      .s_araddr,
      .s_rvalid,
      .s_rready,
      .s_rdata,
      .s_rresp,
      .start,
      .abort_cmd,
      .n_tokens,
      .entry_pc,
      .v_init,
      .v_stride,
      .prog_we,
      .prog_waddr,
      .prog_wdata,
      .trace_raddr,
      .trace_rdata,
      .busy,
      .done,
      .error,
      .dropped,
      .overrun,
      .code,
      .pc,
      .token(t),
      .calls,
      .cycles,
      .err_info,
      .trace_count,
      .hash,
      .hash_acc,
      .hash_count
  );

  asp_ram_sdp #(
      .AW(STORE_AW),
      .DW(WORD)
  ) u_store (  // records from word 0, the operand table from TABLE_WORD0
      .clk,
      .wr_en  (prog_we),
      .wr_addr(prog_waddr),
      .wr_data(prog_wdata),
      .rd_addr,
      .rd_data
  );

  asp_ram_sdp #(
      .AW(TRACE_AW),
      .DW(ENTRY_W)
  ) u_trace_mem (
      .clk,
      .wr_en  (trace_we),
      .wr_addr(trace_waddr),
      .wr_data(trace_wdata),
      .rd_addr(trace_raddr),
      .rd_data(trace_rdata)
  );

  op_seq_arb #(
      .REC_AW  (REC_AW),
      .STORE_AW(STORE_AW)
  ) u_arb (  // the step's record, or the one after a call (op_seq_ahead)
      .st_fe_go,
      .la_fe_go,
      .st_cmp_go,
      .la_cmp_go,
      .fe_go,
      .cmp_go,
      .la_fe_sel,
      .la_fe_idx,
      .pc,
      .fe_idx,
      .cmp_busy,
      .cmp_tab_addr,
      .fe_addr,
      .rd_addr
  );

  op_seq_fetch #(
      .REC_AW  (REC_AW),
      .STORE_AW(STORE_AW)
  ) u_fetch (
      .clk,
      .rst_n,
      .go     (fe_go),
      .rec_idx(fe_idx),
      .rd_addr(fe_addr),
      .rd_data,
      .rec,
      .done   (fe_done)
  );

  op_seq_step #(
      .REC_AW (REC_AW),
      .N_UNITS(N_UNITS)
  ) u_step (
      .clk,
      .rst_n,
      .start,
      .abort_cmd,
      .host_drop,
      .n_tokens,
      .entry_pc,
      .run_start,
      .tok_step,
      .t,
      .fe_go   (st_fe_go),
      .fe_done,
      .rec_head(rec[HEAD_W-1:0]),
      .cmp_go  (st_cmp_go),
      .cmp_done_valid,
      .cmp_done_err,
      .is_go,
      .is_done_valid,
      .is_done_err,
      .is_started,
      .la_take,
      .la_busy,
      .la_prepared,
      .la_err,
      .wt_go,
      .wt_abort,
      .wt_done_valid,
      .wt_done_err,
      .wt_done_info,
      .tr_valid,
      .tr_call,
      .tr_err,
      .tr_written,
      .busy,
      .done,
      .error,
      .code,
      .pc,
      .calls,
      .err_info,
      .dropped
  );

  op_seq_tokens u_tokens (
      .clk,
      .rst_n,
      .load(run_start),
      .step(tok_step),
      .v_init,
      .v_stride,
      .t,
      .v
  );

  op_seq_ahead #(
      .REC_AW (REC_AW),
      .N_UNITS(N_UNITS)
  ) u_ahead (
      .clk,
      .rst_n,
      .clear   (run_start),
      .go      (wt_go),
      .pc,
      .fe_go   (la_fe_go),
      .fe_sel  (la_fe_sel),
      .fe_idx  (la_fe_idx),
      .fe_done,
      .rec_head(rec[HEAD_W-1:0]),
      .cmp_go  (la_cmp_go),
      .cmp_done_valid,
      .cmp_done_err,
      .take    (la_take),
      .busy    (la_busy),
      .prepared(la_prepared),
      .err     (la_err)
  );

  op_seq_compare #(
      .N_ENG      (N_ENG),
      .TAB_AW     (TAB_AW),
      .STORE_AW   (STORE_AW),
      .TABLE_WORD0(TABLE_WORD0),
      .SH_AW      (SH_AW)
  ) u_compare (
      .clk,
      .rst_n,
      .go        (cmp_go),
      .rec,
      .v,
      .tab_addr  (cmp_tab_addr),
      .tab_data  (rd_data),
      .sh_idx,
      .sh_held,
      .sh_val    (sh_rd_val),
      .sh_set_en (sh_set),
      .sh_off,
      .sh_wval,
      .busy      (cmp_busy),
      .done_valid(cmp_done_valid),
      .done_err  (cmp_done_err)
  );

  op_seq_shadow #(
      .N_SH (N_SH),
      .SH_AW(SH_AW)
  ) u_shadow (
      .clk,
      .rst_n,
      .clear   (run_start),
      .forget  (sh_forget),
      .set_en  (sh_set),
      .set_idx (sh_idx),
      .set_off (sh_off),
      .set_val (sh_wval),
      .cmp_busy,
      .cmp_idx (sh_idx),
      .cmp_held(sh_held),
      .pending (sh_pending),
      .taken   (sh_taken),
      .rd_off  (sh_rd_off),
      .rd_val  (sh_rd_val)
  );

  op_seq_issue u_issue (
      .clk,
      .rst_n,
      .go        (is_go),
      .rec,
      .v,
      .pending   (sh_pending),
      .rd_off    (sh_rd_off),
      .rd_val    (sh_rd_val),
      .taken     (sh_taken),
      .forget    (sh_forget),
      .done_valid(is_done_valid),
      .done_err  (is_done_err),
      .started   (is_started),
      .ex_valid,
      .ex_ready,
      .ex_write,
      .ex_addr,
      .ex_wdata,
      .rsp_valid,
      .rsp_owner,
      .rsp_rdata,
      .rsp_err
  );

  op_seq_wait u_wait (
      .clk,
      .rst_n,
      .init      (run_start),
      .go        (wt_go),
      .abort_pend(wt_abort),
      .expected  (rec[EXP_LSB+:WORD]),
      .watchdog  (rec[WD_LSB+:WD_W]),
      .done_valid(wt_done_valid),
      .done_err  (wt_done_err),
      .done_info (wt_done_info),
      .wt_valid,
      .wt_ready,
      .wt_write,
      .wt_addr,
      .wt_wdata,
      .rsp_valid,
      .rsp_owner,
      .rsp_rdata,
      .rsp_err
  );

  op_seq_bus u_bus (
      .clk,
      .rst_n,
      .ex_valid,
      .ex_ready,
      .ex_write,
      .ex_addr,
      .ex_wdata,
      .wt_valid,
      .wt_ready,
      .wt_write,
      .wt_addr,
      .wt_wdata,
      .rsp_valid,
      .rsp_owner,
      .rsp_rdata,
      .rsp_err,
      .m_awvalid,
      .m_awready,
      .m_awaddr,
      .m_wvalid,
      .m_wready,
      .m_wdata,
      .m_wstrb,
      .m_bvalid,
      .m_bready,
      .m_bresp,
      .m_arvalid,
      .m_arready,
      .m_araddr,
      .m_rvalid,
      .m_rready,
      .m_rdata,
      .m_rresp
  );

  op_seq_trace #(
      .TRACE_AW(TRACE_AW)
  ) u_trace (
      .clk,
      .rst_n,
      .run_start (run_start),
      .running   (busy),
      .mark_start(is_started),
      .start_unit(rec[UNIT_LSB+:UNIT_W]),
      .give_up   (wt_abort),
      .done_valid(tr_valid),
      .done_call (tr_call),
      .done_err  (tr_err),
      .hash,
      .hash_count,
      .wr_en     (trace_we),
      .wr_addr   (trace_waddr),
      .wr_data   (trace_wdata),
      .written   (tr_written),
      .count     (trace_count),
      .cycles
  );

endmodule : op_seq
