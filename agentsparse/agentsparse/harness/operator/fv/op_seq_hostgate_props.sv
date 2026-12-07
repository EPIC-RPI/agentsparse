// Properties: op_seq_hostgate (asp prove --harness operator op_seq_hostgate)
// prove:      depth=24
//
// The gate keeps the valid/ready contract on the channels it drives (AW and W towards the
// register bus); it forwards a write's W only after that write's AW; and while the
// sequencer is busy (as it was when the write was decided) no write to the shell passes,
// SOFT_RESET and the sequencer's window 0xE00..0xEFF aside; such a write is answered OKAY
// and counted on dropped. The host's and the bus's side of the contract are assumed:
// the host has one write in flight (AXI-Lite as XRT drives it) with one W, and the bus
// answers B only for a write it was given. The host gets B only after its W was taken
// (a dropped write's W included).
//
// The start race: START's B reaches the host one cycle before busy
// rises, and the gate decides the host's next write in the cycle after that B, with the
// busy of that same cycle: no slack. Assumed here (m_busy_after_start): busy is high in
// the cycle after the host took the B of a START write. It rests on two proven links and
// the crossbar between them: op_seq_regs pulses start in the cycle that write's B is
// first offered (op_seq_regs_props.sv, a_start_with_b), op_seq_step is busy the cycle
// after (op_seq_step_props.sv, a_busy_after_start), and op_seq_xbar (NO_LATENCY) passes
// B on in the cycle it is offered or later, never earlier; a later B can find busy low
// only if the program has halted since, when a passing write is right. Asserted
// (a_start_race): a shell write decided in that cycle is dropped, never forwarded.
// The assumption is discharged in the composed proof op_seq_hostpath_props.sv (gate,
// crossbar and op_seq_regs together, busy abstracted by op_seq_step's proven facts).

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_hostgate_chk (
    input logic                       clk,
    input logic                       rst_n,
    input logic                       s_awvalid,
    input logic                       s_awready,
    input logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input logic                       s_wvalid,
    input logic                       s_wready,
    input logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input logic                       s_bvalid,
    input logic                       s_bready,
    input logic [ `MP_AXI_RESP_W-1:0] s_bresp,
    input logic                       m_awvalid,
    input logic                       m_awready,
    input logic [`MP_AXIL_ADDR_W-1:0] m_awaddr,
    input logic                       m_wvalid,
    input logic                       m_wready,
    input logic                       m_bvalid,
    input logic                       m_bready,
    input logic                       busy,
    input logic                       dropped
);
  logic seen_q = 1'b0;  // a reset has passed
  logic pend_q = 1'b0;  // a host write is in flight (AW offered, B not yet taken)
  logic busy_q = 1'b0;  // busy when that write was first offered
  logic m_aw_q = 1'b0;  // its AW went downstream, its W not yet
  logic m_w_q = 1'b0;  // its W went downstream, its B not yet
  logic s_w_q = 1'b0;  // the host's W of the write in flight was taken
  logic ctrl_q = 1'b0;  // the write in flight names CTRL (0xE00)
  logic go_q = 1'b0;  // its W set START
  logic after_q = 1'b0;  // the host took a START write's B last cycle
  logic race_q = 1'b0;  // the write in flight is a shell write decided in that cycle
  logic live, ok_addr;
  assign live = rst_n && seen_q;
  assign ok_addr = (s_awaddr >= 'hE00 && s_awaddr < 'hF00) || s_awaddr == 'h018;
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) {pend_q, m_aw_q, m_w_q, s_w_q} <= '0;
    else begin
      if (s_awvalid && !pend_q)
        {pend_q, busy_q, ctrl_q, race_q} <= {1'b1, busy, s_awaddr == 'hE00, after_q && !ok_addr};
      if (s_bvalid && s_bready) {pend_q, s_w_q} <= 2'b00;
      if (s_wvalid && s_wready) {s_w_q, go_q} <= {1'b1, s_wdata[0]};
      after_q <= s_bvalid && s_bready && ctrl_q && go_q;
      if (m_awvalid && m_awready) m_aw_q <= 1'b1;
      if (m_wvalid && m_wready) {m_aw_q, m_w_q} <= 2'b01;
      if (m_bvalid && m_bready) m_w_q <= 1'b0;
    end
  end
  always @(posedge clk) begin
    if (live) begin
      m_one_write : assume (!(s_awvalid && pend_q && s_bvalid && s_bready));
      m_w_after_aw : assume (!s_wvalid || pend_q || s_awvalid);
      m_one_w : assume (!s_wvalid || !s_w_q);  // one W per write
      m_b_after_w : assume (!m_bvalid || m_w_q);  // the bus answers a write it was given
      m_busy_after_start : assume (!after_q || busy);  // the start race (header)
      a_w_after_aw : assert (!m_wvalid || m_aw_q);
      a_no_shell_write_busy : assert (!(m_awvalid && pend_q && busy_q && !ok_addr));
      a_drop_counted : assert (!dropped || (pend_q && busy_q && !ok_addr));
      a_okay : assert (!s_bvalid || s_bresp == '0 || m_bvalid);
      a_b_after_w : assert (!s_bvalid || s_w_q);  // B only once the host's W was taken
      c_drop : cover (dropped);
      c_pass : cover (m_awvalid && m_awready && busy_q);
      a_start_race : assert (!(m_awvalid && pend_q && race_q));
      c_race : cover (after_q && s_awvalid && !pend_q && !ok_addr);
    end
  end
endmodule

bind op_seq_hostgate asp_stream_in_chk #(.W(`MP_AXIL_ADDR_W)) u_saw_chk (.clk, .rst_n, .valid(s_awvalid), .ready(s_awready), .data(s_awaddr));
bind op_seq_hostgate asp_stream_in_chk #(.W(`MP_AXIL_DATA_W + `MP_AXIL_STRB_W)) u_sw_chk (.clk, .rst_n, .valid(s_wvalid), .ready(s_wready), .data({s_wdata, s_wstrb}));
bind op_seq_hostgate asp_stream_out_chk #(.W(`MP_AXIL_ADDR_W)) u_maw_chk (.clk, .rst_n, .valid(m_awvalid), .ready(m_awready), .data(m_awaddr));
bind op_seq_hostgate asp_stream_out_chk #(.W(`MP_AXIL_DATA_W + `MP_AXIL_STRB_W)) u_mw_chk (.clk, .rst_n, .valid(m_wvalid), .ready(m_wready), .data({m_wdata, m_wstrb}));
bind op_seq_hostgate asp_stream_in_chk #(.W(`MP_AXI_RESP_W)) u_mb_chk (.clk, .rst_n, .valid(m_bvalid), .ready(m_bready), .data(m_bresp));
bind op_seq_hostgate op_seq_hostgate_chk u_chk (.clk, .rst_n, .s_awvalid, .s_awready, .s_awaddr, .s_wvalid, .s_wready, .s_wdata, .s_bvalid, .s_bready, .s_bresp, .m_awvalid, .m_awready, .m_awaddr, .m_wvalid, .m_wready, .m_bvalid, .m_bready, .busy, .dropped);
