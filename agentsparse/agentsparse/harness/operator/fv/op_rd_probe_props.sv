// Properties: op_rd_probe (live assertions in the operator simulations that bind them:
//             engine_sim and the sim/fastsim backends; asp prove --harness operator
//             op_rd_probe: k-induction, the 512-bit fold makes bit-level pdr time out)
// prove:      engine=smtbmc depth=12
//
// The reader's streams keep the valid/ready contract, and the reader's own idea of what
// it is owed agrees with what it asked for: the checker counts the bursts requested (req
// handshakes) and not yet answered (response beats with last) from the handshakes alone,
// and asserts that this count is what the reader believes (back_q - issue_q in READ, none
// outside it), so a reader that counts responses or requests wrongly fails here.
//
// Assumed here, NOT proven at the shipped header: the memory answers only a burst it was
// asked for (a response beat arrives only while the checker's count is above zero). In the
// shell that is the read adapter's guarantee, proven as mp_rd_adapter.a_rsp_for_request
// at a narrow header point only (one tag bit, 4 outstanding, a 4-deep FIFO;
// fv/mp_rd_adapter_props.sv), itself under the AXI slave's rules and with the adapter
// never reset while a burst is in flight. In every simulation the assumption is checked,
// so a beat that outlives a soft reset, or one nobody asked for, stops the simulation. (Before 2026-11-24 the assumption read the reader's own counters,
// so a counter bug changed the environment and proved.)

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_rd_probe_props #(
    parameter int unsigned REQ_W = 1,
    parameter int unsigned OUT_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic [1:0] state_q,
    input logic [31:0] back_q,
    input logic [31:0] issue_q,
    input logic rsp_valid,
    input logic rsp_ready,
    input logic rsp_last,
    input logic req_valid,
    input logic req_ready,
    input logic [REQ_W-1:0] req_payload,
    input logic out_valid,
    input logic out_ready,
    input logic [OUT_W-1:0] out_data
);

  localparam logic [1:0] READ = 2'd2;  // op_rd_probe's state READ
  logic seen_q = 1'b0;  // a reset has passed
  logic [31:0] owed_q = '0;  // bursts requested and not answered, from the handshakes
  logic req_fire, rsp_end;

  assign req_fire = req_valid && req_ready;
  assign rsp_end  = rsp_valid && rsp_ready && rsp_last;

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) owed_q <= '0;
    else owed_q <= owed_q + 32'(req_fire) - 32'(rsp_end);
  end

  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_rsp_owed : assume (!rsp_valid || owed_q != '0);  // mp_rd_adapter.a_rsp_for_request
      a_owed : assert (owed_q == (state_q == READ ? back_q - issue_q : '0));
      // the reader's counts (they make the proof inductive): never more requests to make
      // than responses to receive, and both zero outside READ
      a_owed_order : assert (issue_q <= back_q);
      a_counts_idle : assert (state_q == READ || (issue_q == '0 && back_q == '0));
      c_burst_answered : cover (rsp_end);
      c_answered_while_asking : cover (rsp_end && req_valid);
    end
  end

`ifdef FORMAL
  // the stream checkers' own "a reset has passed" is this one (a lemma for k-induction,
  // which starts from any state; in simulation the flags may sample the first reset write
  // on either side of a clock edge at time 0, so it could fire before reset is released)
  always_comb a_seen_same : assert (u_req_chk.seen_q == seen_q && u_out_chk.seen_q == seen_q);
`endif

  asp_stream_out_chk #(.W(REQ_W), .FAIR(2)) u_req_chk (
      .clk, .rst_n, .valid(req_valid), .ready(req_ready), .data(req_payload)
  );
  asp_stream_out_chk #(.W(OUT_W), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_data)
  );

endmodule

bind op_rd_probe op_rd_probe_props #(.REQ_W($bits({req_addr, req_beats, req_tag})),
    .OUT_W($bits(out_data))) u_props (.clk, .rst_n, .state_q(state_q), .back_q(back_q),
    .issue_q(issue_q), .rsp_valid, .rsp_ready, .rsp_last, .req_valid, .req_ready,
    .req_payload({req_addr, req_beats, req_tag}), .out_valid, .out_ready, .out_data);
/* verilator lint_on PROCASSINIT */
