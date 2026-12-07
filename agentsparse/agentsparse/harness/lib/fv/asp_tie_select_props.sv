// Properties: asp_tie_select (asp prove --library asp_tie_select; live assertions in
//             every simulation that instantiates it).
// prove:      MAG_W=2 CNT_W=2 DW=3
// prove:      MAG_W=1 CNT_W=1 DW=1
//
// Both streams keep the valid/ready contract. The keep decision against the contract,
// from the checker's own copies of thr, take and the ties kept since load: an element
// above thr is kept, one equal to thr is kept while fewer than take were, one below is
// dropped; a kept element is the next one out, unchanged; nothing comes out that was not
// kept. The caller's rule, assumed in a proof and checked in simulation: load only while
// no kept element is held.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_tie_select_props #(
    parameter int unsigned MAG_W = 1,  // magnitude bits
    parameter int unsigned CNT_W = 1,  // tie budget bits
    parameter int unsigned DW = 1  // payload bits
) (
    input logic             clk,
    input logic             rst_n,
    input logic             load,
    input logic [MAG_W-1:0] thr,
    input logic [CNT_W-1:0] take,
    input logic             in_valid,
    input logic             in_ready,
    input logic [MAG_W-1:0] in_mag,
    input logic [   DW-1:0] in_data,
    input logic             out_valid,
    input logic             out_ready,
    input logic [   DW-1:0] out_data,
    input logic             keep
);

  logic seen_q = 1'b0;  // a reset has passed
  logic [MAG_W-1:0] thr_q = '0;  // the checker's copy of the loaded threshold
  logic [CNT_W-1:0] take_q = '0;  // and of the tie budget
  logic [CNT_W:0] ties_q = '0;  // ties kept since the load
  logic held_q = 1'b0;  // a kept element waits at the output
  logic [DW-1:0] want_q = '0;  // that element
  logic fire, live, want_keep;

  assign live = rst_n && seen_q;
  assign fire = in_valid && in_ready;
  assign want_keep = (in_mag > thr_q) || (in_mag == thr_q && ties_q < (CNT_W + 1)'(take_q));

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      thr_q  <= '0;
      take_q <= '0;
      ties_q <= '0;
      held_q <= 1'b0;
      want_q <= '0;
    end else begin
      if (out_valid && out_ready) held_q <= 1'b0;
      if (fire && keep) begin
        held_q <= 1'b1;
        want_q <= in_data;
        if (in_mag == thr_q) ties_q <= ties_q + 1'b1;
      end
      if (load) begin
        thr_q  <= thr;
        take_q <= take;
        ties_q <= '0;
      end
    end
  end

  // checked at the clock edge: an input a testbench drives mid-cycle is seen as the
  // module samples it
  always @(posedge clk) begin
    if (live) begin
      m_load_when_empty : assume (!load || !held_q);
      if (fire) a_keep : assert (keep == want_keep);
      a_out_held : assert (out_valid == held_q);
      if (out_valid) a_out_data : assert (out_data == want_q);
      if (load) a_no_accept_on_load : assert (!in_ready);
      c_tie_kept : cover (fire && keep && in_mag == thr_q);
      c_tie_dropped : cover (fire && !keep && in_mag == thr_q);
    end
  end

  asp_stream_in_chk #(.W(MAG_W + DW)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data({in_mag, in_data})
  );
  asp_stream_out_chk #(.W(DW), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_data)
  );

endmodule

bind asp_tie_select asp_tie_select_props #(.MAG_W(MAG_W), .CNT_W(CNT_W), .DW(DW)) u_props (.*);
/* verilator lint_on PROCASSINIT */
