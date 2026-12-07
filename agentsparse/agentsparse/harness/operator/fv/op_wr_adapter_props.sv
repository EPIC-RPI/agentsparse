// Properties: op_wr_adapter (tests/test_operator_write_port.py runs asp prove on them;
//             bound as live assertions in every kernel simulation with a write port)
//
// The streams keep the valid/ready contract (the unit's request and beat streams are
// assumed to, the AXI AW channel is asserted to; W follows from a_w_is_beat). A burst on
// AW is the last request taken (address, beats - 1, INCR, the beat size); a W beat passes
// only once its burst's AW was taken, carrying the unit's data, byte enables and last flag
// unchanged; wr_pending is the count of requests taken minus B responses, never above
// `OP_WR_MAX_PEND. Assumed of the memory: a B response only for a burst whose last beat
// was written and not yet acknowledged (the AXI slave's rule). Proven by k-induction on
// the word-level model (the 256-bit beat makes bit-level pdr time out).
// prove: engine=smtbmc depth=8

`include "mp_params.svh"
`include "op_wr_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_wr_adapter_props (
    input logic clk,
    input logic rst_n,
    input logic wr_valid,
    input logic wr_ready,
    input logic [`MP_ADDR_W-1:0] wr_addr,
    input logic [`MP_BEATS_W-1:0] wr_beats,
    input logic wr_dvalid,
    input logic wr_dready,
    input logic [`MP_BEAT_W-1:0] wr_data,
    input logic [`MP_BEAT_BYTES-1:0] wr_dstrb,
    input logic wr_dlast,
    input logic [`OP_WR_PEND_W-1:0] wr_pending,
    input logic m_awvalid,
    input logic m_awready,
    input logic [`MP_ADDR_W-1:0] m_awaddr,
    input logic [`MP_AXI_LEN_W-1:0] m_awlen,
    input logic [`MP_AXI_SIZE_W-1:0] m_awsize,
    input logic [`MP_AXI_BURST_W-1:0] m_awburst,
    input logic m_wvalid,
    input logic m_wready,
    input logic [`MP_BEAT_W-1:0] m_wdata,
    input logic [`MP_BEAT_BYTES-1:0] m_wstrb,
    input logic m_wlast,
    input logic m_bvalid,
    input logic m_bready,
    // the adapter's own state (bound by name): the invariants that make the proof inductive
    input logic aw_q,
    input logic [`OP_WR_PEND_W-1:0] pend_q,
    input logic [`OP_WR_PEND_W-1:0] wcred_q
);

  localparam int unsigned PW = `OP_WR_PEND_W + 1;  // shadow counts: one bit of headroom

  logic seen_q = 1'b0;  // a reset has passed
  logic [`MP_ADDR_W-1:0] addr_q;  // the last request taken
  logic [`MP_AXI_LEN_W-1:0] len_q;
  logic [PW-1:0] s_pend_q = '0;  // requests taken - B responses
  logic [PW-1:0] s_open_q = '0;  // AWs taken - bursts whose last beat was written
  logic [PW-1:0] s_owed_q = '0;  // bursts written - B responses
  logic live, req_fire, aw_fire, w_end, b_fire;

  assign live     = rst_n && seen_q;
  assign req_fire = wr_valid && wr_ready;
  assign aw_fire  = m_awvalid && m_awready;
  assign w_end    = m_wvalid && m_wready && m_wlast;
  assign b_fire   = m_bvalid && m_bready;

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      s_pend_q <= '0;
      s_open_q <= '0;
      s_owed_q <= '0;
      addr_q   <= '0;
      len_q    <= '0;
    end else begin
      s_pend_q <= s_pend_q + PW'(req_fire) - PW'(b_fire);
      s_open_q <= s_open_q + PW'(aw_fire) - PW'(w_end);
      s_owed_q <= s_owed_q + PW'(w_end) - PW'(b_fire);
      if (req_fire) begin
        addr_q <= wr_addr;
        len_q  <= `MP_AXI_LEN_W'(wr_beats - 1'b1);
      end
    end
  end

  always @(posedge clk) begin
    if (live) begin
      m_b_owed : assume (!m_bvalid || s_owed_q != '0);
      m_beats : assume (!wr_valid
                        || (wr_beats != '0 && wr_beats <= `MP_BEATS_W'(`MP_MAX_BURST)));
      a_pending : assert (PW'(wr_pending) == s_pend_q && s_pend_q <= PW'(`OP_WR_MAX_PEND));
      a_aw_is_request : assert (!m_awvalid || (m_awaddr == addr_q && m_awlen == len_q
                                && m_awburst == `MP_AXI_BURST_W'(1)
                                && m_awsize == `MP_AXI_SIZE_W'($clog2(`MP_BEAT_BYTES))));
      a_w_after_aw : assert (!m_wvalid || s_open_q != '0);
      a_w_is_beat : assert (m_wvalid == (wr_dvalid && s_open_q != '0)
                            && wr_dready == (m_wready && s_open_q != '0)
                            && (!m_wvalid || (m_wdata == wr_data && m_wstrb == wr_dstrb
                                              && m_wlast == wr_dlast)));
      a_b_taken : assert (m_bready);
      // the adapter's counters are the shadow counts: requests = the AW held + AWs taken
      a_counts : assert (PW'(pend_q) == s_pend_q && PW'(wcred_q) == s_open_q
                         && s_open_q <= s_pend_q && s_owed_q <= s_pend_q
                         && s_pend_q == PW'(aw_q) + s_open_q + s_owed_q);
      c_masked_beat : cover (m_wvalid && m_wready && m_wstrb != '1 && m_wstrb != '0);
      c_two_pending : cover (s_pend_q == PW'(2) && b_fire);
    end
  end

  asp_stream_in_chk #(.W($bits({wr_addr, wr_beats}))) u_wr_chk (
      .clk, .rst_n, .valid(wr_valid), .ready(wr_ready), .data({wr_addr, wr_beats})
  );
  asp_stream_in_chk #(.W($bits({wr_data, wr_dstrb, wr_dlast}))) u_wd_chk (
      .clk, .rst_n, .valid(wr_dvalid), .ready(wr_dready), .data({wr_data, wr_dstrb, wr_dlast})
  );
  asp_stream_out_chk #(.W($bits({m_awaddr, m_awlen, m_awsize, m_awburst}))) u_aw_chk (
      .clk, .rst_n, .valid(m_awvalid), .ready(m_awready),
      .data({m_awaddr, m_awlen, m_awsize, m_awburst})
  );
  // W needs no checker of its own: a_w_is_beat makes it the unit's beat stream, gated by a
  // credit that only a taken last beat lowers, so it keeps the contract the unit keeps

endmodule

bind op_wr_adapter op_wr_adapter_props u_props (.*);
/* verilator lint_on PROCASSINIT */
