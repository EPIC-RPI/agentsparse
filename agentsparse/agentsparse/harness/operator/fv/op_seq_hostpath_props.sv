// Properties: op_seq_hostpath (asp prove --harness operator op_seq_hostpath)
// prove:      depth=20 timeout=900
//
// A composed proof of "no host write reaches the shell while a program runs". The wrapper
// op_seq_hostpath below (formal only: it exists in this file, the kernel top joins the
// same modules in seq_build.add_to_top) holds the host's path as the kernel builds it:
// the host's AXI-Lite port -> op_seq_hostgate -> op_seq_xbar (the vendored PULP
// axi_lite_xbar) slave 0; the sequencer's master -> op_seq_xbar slave 1; xbar master 0
// -> the shell's register bus (free, answering as AXI-Lite allows); xbar master 1 ->
// op_seq_regs (the real register block, whose START pulse starts a program). Only
// op_seq_step is abstracted, by the two facts op_seq_step_props.sv proves about busy:
// busy rises only in the cycle after a start pulse seen while idle, and it does rise
// then (a_busy_after_start); it may fall at any time.
//
// Telling host writes apart from the sequencer's (both reach the shell through xbar
// master 0): a symbolic address A (a free input held constant), outside the window
// 0xE00..0xEFF and other than SOFT_RESET, that the sequencer's master never writes.
// Nothing is lost by the restriction: the gate, the xbar and the register block decide
// on an address only through the window decode (and the gate through A == SOFT_RESET),
// so a sequencer write to A is routed and timed exactly as one to any other shell
// address, and A ranges over every shell address but SOFT_RESET in the proof.
//
// Asserted: while busy, no AW to A is taken on the shell's bus (a_no_host_aw_busy), and
// no W of a write to A is taken there (a_no_host_w_busy). This covers the start race of
// op_seq_hostgate_props.sv, which that file had to assume (m_busy_after_start): here the
// xbar's B path, op_seq_regs' start pulse and the busy rise are all in the model. It
// also covers a host write in flight when START arrives: the gate holds one host write
// until its B (S_PASS_W), so the host's START write is not taken by the gate before an
// earlier shell write's AW, W and B have all passed. (The PULP axi_lite_demux alone
// would NOT order them: with MaxTrans 1 it forwards the next AW to another master port
// once the previous W has passed, before that write's B; axi_lite_demux.sv lines
// 240-311: only the W waits for the B fifo.)
//
// Assumed: AXI-Lite stream rules on every channel the wrapper's free inputs drive
// (asp_stream_in_chk: valid held, payload stable); the shell's bus answers B only for a
// write it was given (AW and W taken) and R only for a read; the sequencer's master is
// quiet while the sequencer is idle (no request offered, no write or read open: its
// transactions are issued and answered between op_seq_step's leaving and re-entering
// S_IDLE, op_seq_bus_props.sv and op_seq_step); the busy facts above.
// Also asserted (a_regs_pair, a_start_sent, a_abort_sent): every write op_seq_regs takes
// is one a master sent, its address and data paired as that master paired them, so
// start and abort_cmd pulse only for a write to CTRL (word 0) with START / ABORT set; the
// sequencer's master is assumed to have one write in flight (op_seq_bus_props.sv).
// Covered: a host write to A reaching the shell while idle (c_host_reaches), a host
// write dropped while busy (c_drop), a program started by the host (c_busy), the
// sequencer writing the shell while busy (c_seq_writes). Run time: abc pdr about
// 160 s on this host (the pairing assertions; 15 s without them), so the budget is 900 s.

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_hostpath (
    input logic clk,
    input logic rst_n,

    // the host's port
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

    // the sequencer's master (op_seq_bus), free
    input  logic                       q_awvalid,
    output logic                       q_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] q_awaddr,
    input  logic                       q_wvalid,
    output logic                       q_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] q_wdata,
    input  logic [`MP_AXIL_STRB_W-1:0] q_wstrb,
    output logic                       q_bvalid,
    input  logic                       q_bready,
    output logic [ `MP_AXI_RESP_W-1:0] q_bresp,
    input  logic                       q_arvalid,
    output logic                       q_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] q_araddr,
    output logic                       q_rvalid,
    input  logic                       q_rready,
    output logic [`MP_AXIL_DATA_W-1:0] q_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] q_rresp,

    // the shell's register bus, free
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

    input  logic                       busy,      // op_seq_step's, abstracted (header)
    input  logic [`MP_AXIL_ADDR_W-1:0] a_addr,    // the symbolic address A
    output logic                       dropped,
    output logic                       start
);
  logic                       hg_awvalid, hg_awready, hg_wvalid, hg_wready, hg_bvalid;
  logic                       hg_bready, hg_arvalid, hg_arready, hg_rvalid, hg_rready;
  logic [`MP_AXIL_ADDR_W-1:0] hg_awaddr, hg_araddr;
  logic [`MP_AXIL_DATA_W-1:0] hg_wdata, hg_rdata;
  logic [`MP_AXIL_STRB_W-1:0] hg_wstrb;
  logic [ `MP_AXI_RESP_W-1:0] hg_bresp, hg_rresp;
  logic                       r_awvalid, r_awready, r_wvalid, r_wready, r_bvalid, r_bready;
  logic                       r_arvalid, r_arready, r_rvalid, r_rready;
  logic [`MP_AXIL_ADDR_W-1:0] r_awaddr, r_araddr;
  logic [`MP_AXIL_DATA_W-1:0] r_wdata, r_rdata;
  logic [`MP_AXIL_STRB_W-1:0] r_wstrb;
  logic [ `MP_AXI_RESP_W-1:0] r_bresp, r_rresp;
  logic                       abort_cmd, prog_we;
  logic [31:0] n_tokens, entry_pc, prog_wdata;
  logic [255:0] v_init, v_stride;
  logic [12:0] prog_waddr;
  logic [8:0] trace_raddr;

  op_seq_hostgate u_gate (
      .clk, .rst_n,
      .s_awvalid, .s_awready, .s_awaddr, .s_wvalid, .s_wready, .s_wdata, .s_wstrb,
      .s_bvalid, .s_bready, .s_bresp, .s_arvalid, .s_arready, .s_araddr, .s_rvalid,
      .s_rready, .s_rdata, .s_rresp,
      .m_awvalid(hg_awvalid), .m_awready(hg_awready), .m_awaddr(hg_awaddr),
      .m_wvalid(hg_wvalid), .m_wready(hg_wready), .m_wdata(hg_wdata), .m_wstrb(hg_wstrb),
      .m_bvalid(hg_bvalid), .m_bready(hg_bready), .m_bresp(hg_bresp),
      .m_arvalid(hg_arvalid), .m_arready(hg_arready), .m_araddr(hg_araddr),
      .m_rvalid(hg_rvalid), .m_rready(hg_rready), .m_rdata(hg_rdata), .m_rresp(hg_rresp),
      .busy, .dropped
  );

  op_seq_xbar u_xbar (
      .clk, .rst_n, .rst_ni(rst_n),
      .s0_awvalid(hg_awvalid), .s0_awready(hg_awready), .s0_awaddr(hg_awaddr),
      .s0_wvalid(hg_wvalid), .s0_wready(hg_wready), .s0_wdata(hg_wdata),
      .s0_wstrb(hg_wstrb), .s0_bvalid(hg_bvalid), .s0_bready(hg_bready),
      .s0_bresp(hg_bresp), .s0_arvalid(hg_arvalid), .s0_arready(hg_arready),
      .s0_araddr(hg_araddr), .s0_rvalid(hg_rvalid), .s0_rready(hg_rready),
      .s0_rdata(hg_rdata), .s0_rresp(hg_rresp),
      .s1_awvalid(q_awvalid), .s1_awready(q_awready), .s1_awaddr(q_awaddr),
      .s1_wvalid(q_wvalid), .s1_wready(q_wready), .s1_wdata(q_wdata), .s1_wstrb(q_wstrb),
      .s1_bvalid(q_bvalid), .s1_bready(q_bready), .s1_bresp(q_bresp),
      .s1_arvalid(q_arvalid), .s1_arready(q_arready), .s1_araddr(q_araddr),
      .s1_rvalid(q_rvalid), .s1_rready(q_rready), .s1_rdata(q_rdata), .s1_rresp(q_rresp),
      .m0_awvalid(m_awvalid), .m0_awready(m_awready), .m0_awaddr(m_awaddr),
      .m0_wvalid(m_wvalid), .m0_wready(m_wready), .m0_wdata(m_wdata), .m0_wstrb(m_wstrb),
      .m0_bvalid(m_bvalid), .m0_bready(m_bready), .m0_bresp(m_bresp),
      .m0_arvalid(m_arvalid), .m0_arready(m_arready), .m0_araddr(m_araddr),
      .m0_rvalid(m_rvalid), .m0_rready(m_rready), .m0_rdata(m_rdata), .m0_rresp(m_rresp),
      .m1_awvalid(r_awvalid), .m1_awready(r_awready), .m1_awaddr(r_awaddr),
      .m1_wvalid(r_wvalid), .m1_wready(r_wready), .m1_wdata(r_wdata), .m1_wstrb(r_wstrb),
      .m1_bvalid(r_bvalid), .m1_bready(r_bready), .m1_bresp(r_bresp),
      .m1_arvalid(r_arvalid), .m1_arready(r_arready), .m1_araddr(r_araddr),
      .m1_rvalid(r_rvalid), .m1_rready(r_rready), .m1_rdata(r_rdata), .m1_rresp(r_rresp)
  );

  op_seq_regs u_regs (
      .clk, .rst_n,
      .s_awvalid(r_awvalid), .s_awready(r_awready), .s_awaddr(r_awaddr),
      .s_wvalid(r_wvalid), .s_wready(r_wready), .s_wdata(r_wdata), .s_wstrb(r_wstrb),
      .s_bvalid(r_bvalid), .s_bready(r_bready), .s_bresp(r_bresp),
      .s_arvalid(r_arvalid), .s_arready(r_arready), .s_araddr(r_araddr),
      .s_rvalid(r_rvalid), .s_rready(r_rready), .s_rdata(r_rdata), .s_rresp(r_rresp),
      .start, .abort_cmd, .n_tokens, .entry_pc, .v_init, .v_stride,
      .prog_we, .prog_waddr, .prog_wdata, .trace_raddr, .trace_rdata('0),
      .busy, .done(1'b0), .error(1'b0), .dropped, .overrun(1'b0), .code('0), .pc('0),
      .token('0), .calls('0), .cycles('0), .err_info('0), .trace_count('0), .hash('0),
      .hash_acc('0), .hash_count('0)
  );

  // ── the checker ───────────────────────────────────────────────────────────────────────
  localparam logic [`MP_AXIL_ADDR_W-1:0] SEQ_BASE = 'hE00, SEQ_END = 'hF00, SR = 'h018;
  logic seen_q = 1'b0;  // a reset has passed
  logic busy_q = 1'b0, start_q = 1'b0;  // last cycle's busy and start
  logic [`MP_AXIL_ADDR_W-1:0] a_q = '0;  // A as it was last cycle
  logic q_wr_q = 1'b0, q_rd_q = 1'b0;  // the sequencer's master has a write / read open
  logic [1:0] m_aw_n = '0, m_w_n = '0, m_b_n = '0, m_ar_n = '0, m_r_n = '0;  // shell bus
  logic [1:0] m_a_q = '0;  // per open shell write (oldest in bit 0): its AW named A
  logic [1:0] m_a_d, open_b;  // m_a_q next, the open writes after this cycle's B
  logic live, w_is_a;
  // the register block's pairing (asked by the item-1 work: a sequencer WRITE of 7 to
  // N_TOKENS ended a fastsim run with ABORTED on the old RTL): the window write each
  // master has open (one each: the gate holds one host write, op_seq_bus one), its word
  // index (address bits [7:2], what op_seq_regs decodes) and data, as the master sent them
  logic hw_aw_q = 1'b0, hw_w_q = 1'b0, qw_aw_q = 1'b0, qw_w_q = 1'b0, qw_win_q = 1'b0;
  logic [5:0] hw_a_q = '0, qw_a_q = '0;
  logic [`MP_AXIL_DATA_W-1:0] hw_d_q = '0, qw_d_q = '0;
  logic host_pair, seq_pair, in_win_hg, in_win_q;
  logic sent_start_q = 1'b0, sent_abort_q = 1'b0;  // the last write op_seq_regs took, as
  // its master sent it, was to CTRL (word 0) with START / ABORT set
  assign in_win_hg = hg_awaddr >= SEQ_BASE && hg_awaddr < SEQ_END;
  assign in_win_q = q_awaddr >= SEQ_BASE && q_awaddr < SEQ_END;
  assign host_pair = hw_aw_q && hw_w_q && u_regs.awaddr_q == hw_a_q
                     && u_regs.wdata_q == hw_d_q;
  assign seq_pair = qw_aw_q && qw_w_q && qw_win_q && u_regs.awaddr_q == qw_a_q
                    && u_regs.wdata_q == qw_d_q;
  assign live = rst_n && seen_q;
  always_ff @(posedge clk) begin
    seen_q  <= seen_q || !rst_n;
    busy_q  <= busy;
    start_q <= start;
    a_q     <= a_addr;
    if (!rst_n) begin
      {q_wr_q, q_rd_q} <= '0;
      {m_aw_n, m_w_n, m_b_n, m_ar_n, m_r_n, m_a_q} <= '0;
    end else begin
      if ((q_awvalid && q_awready) || (q_wvalid && q_wready)) q_wr_q <= 1'b1;
      if (q_bvalid && q_bready) q_wr_q <= 1'b0;
      if (q_arvalid && q_arready) q_rd_q <= 1'b1;
      if (q_rvalid && q_rready) q_rd_q <= 1'b0;
      if (hg_awvalid && hg_awready) {hw_aw_q, hw_a_q} <= {in_win_hg, hg_awaddr[7:2]};
      if (hg_wvalid && hg_wready) {hw_w_q, hw_d_q} <= {hw_aw_q, hg_wdata};
      if (hg_bvalid && hg_bready) {hw_aw_q, hw_w_q} <= 2'b00;
      if (q_awvalid && q_awready) {qw_aw_q, qw_win_q, qw_a_q} <= {1'b1, in_win_q, q_awaddr[7:2]};
      if (q_wvalid && q_wready) {qw_w_q, qw_d_q} <= {1'b1, q_wdata};
      if (q_bvalid && q_bready) {qw_aw_q, qw_w_q, qw_win_q} <= 3'b000;
      if (u_regs.do_write) begin
        sent_start_q <= (host_pair && hw_a_q == '0 && hw_d_q[0])
                        || (seq_pair && qw_a_q == '0 && qw_d_q[0]);
        sent_abort_q <= (host_pair && hw_a_q == '0 && hw_d_q[1])
                        || (seq_pair && qw_a_q == '0 && qw_d_q[1]);
      end
      m_aw_n <= m_aw_n + 2'(m_awvalid && m_awready) - 2'(m_bvalid && m_bready);
      m_w_n  <= m_w_n + 2'(m_wvalid && m_wready) - 2'(m_bvalid && m_bready);
      m_ar_n <= m_ar_n + 2'(m_arvalid && m_arready) - 2'(m_rvalid && m_rready);
      m_a_q  <= m_a_d;
    end
  end
  // the A flags of the shell's open writes, oldest in bit 0 (writes end in order: one B
  // each, at most two open, a_two_open); a W belongs to the oldest write without one
  always_comb begin
    m_a_d  = m_a_q;
    open_b = m_aw_n;
    if (m_bvalid && m_bready) begin
      m_a_d  = {1'b0, m_a_q[1]};
      open_b = m_aw_n - 2'd1;
    end
    if (m_awvalid && m_awready) m_a_d[open_b[0]] = m_awaddr == a_addr;
  end
  // a W taken ahead of its AW (the xbar's mux shows both once it chose the write) belongs
  // to the AW on offer
  assign w_is_a = m_w_n < m_aw_n ? m_a_q[m_w_n[0]] : m_awvalid && m_awaddr == a_addr;
  always @(posedge clk) begin
    if (live) begin
      m_a_const : assume (a_addr == a_q);
      m_a_shell : assume ((a_addr < SEQ_BASE || a_addr >= SEQ_END) && a_addr != SR);
      m_q_not_a : assume (!(q_awvalid && q_awaddr == a_addr));
      m_q_quiet : assume (busy || !(q_awvalid || q_wvalid || q_arvalid || q_wr_q || q_rd_q));
      m_busy_rise : assume (!(busy && !busy_q) || start_q);  // op_seq_step: run_start
      m_busy_start : assume (!(start_q && !busy_q) || busy);  // a_busy_after_start
      m_b_owed : assume (!m_bvalid || (m_aw_n != '0 && m_w_n != '0));
      m_r_owed : assume (!m_rvalid || m_ar_n != '0);
      a_no_host_aw_busy : assert (!(m_awvalid && m_awready && m_awaddr == a_addr && busy));
      a_no_host_w_busy : assert (!(m_wvalid && m_wready && w_is_a && busy));
      a_two_open : assert (m_aw_n != 2'd3 && m_w_n != 2'd3);  // the A flags' depth
      a_w_with_aw : assert (!(m_wvalid && m_wready && m_w_n >= m_aw_n && !m_awvalid));
      c_host_reaches : cover (m_awvalid && m_awready && m_awaddr == a_addr);
      c_drop : cover (dropped && s_awaddr == a_addr);
      c_busy : cover (busy && !busy_q);
      c_seq_writes : cover (busy && m_awvalid && m_awready);
      m_q_one_aw : assume (!(q_awvalid && qw_aw_q));  // op_seq_bus: one write in flight
      m_q_one_w : assume (!(q_wvalid && qw_w_q));
      a_regs_pair : assert (!u_regs.do_write || host_pair || seq_pair);
      a_start_sent : assert (!start || sent_start_q);  // START: a CTRL write with bit 0
      a_abort_sent : assert (!abort_cmd || sent_abort_q);  // ABORT: one with bit 1
      c_seq_window_write : cover (u_regs.do_write && seq_pair && !host_pair);
      c_host_window_write : cover (u_regs.do_write && host_pair && !seq_pair);
    end
  end
endmodule

bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_ADDR_W)) u_saw_chk (.clk, .rst_n, .valid(s_awvalid), .ready(s_awready), .data(s_awaddr));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_DATA_W + `MP_AXIL_STRB_W)) u_sw_chk (.clk, .rst_n, .valid(s_wvalid), .ready(s_wready), .data({s_wdata, s_wstrb}));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_ADDR_W)) u_sar_chk (.clk, .rst_n, .valid(s_arvalid), .ready(s_arready), .data(s_araddr));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_ADDR_W)) u_qaw_chk (.clk, .rst_n, .valid(q_awvalid), .ready(q_awready), .data(q_awaddr));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_DATA_W + `MP_AXIL_STRB_W)) u_qw_chk (.clk, .rst_n, .valid(q_wvalid), .ready(q_wready), .data({q_wdata, q_wstrb}));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_ADDR_W)) u_qar_chk (.clk, .rst_n, .valid(q_arvalid), .ready(q_arready), .data(q_araddr));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXI_RESP_W)) u_mb_chk (.clk, .rst_n, .valid(m_bvalid), .ready(m_bready), .data(m_bresp));
bind op_seq_hostpath asp_stream_in_chk #(.W(`MP_AXIL_DATA_W + `MP_AXI_RESP_W)) u_mr_chk (.clk, .rst_n, .valid(m_rvalid), .ready(m_rready), .data({m_rdata, m_rresp}));
