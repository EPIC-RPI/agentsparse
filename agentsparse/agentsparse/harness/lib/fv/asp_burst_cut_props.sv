// Properties: asp_burst_cut (asp prove --library asp_burst_cut; live assertions in every
//             simulation that instantiates it).
// prove:      ADDR_W=8 LEN_W=5 BEAT_BYTES=2 PAGE_BYTES=8 MAX_BURST=3 MAX_OUT=2
// prove:      ADDR_W=7 LEN_W=4 BEAT_BYTES=4 PAGE_BYTES=16 MAX_BURST=4 MAX_OUT=1
//
// Both streams keep the valid/ready contract. At most MAX_OUT requests are outstanding;
// every request is 1..MAX_BURST beats, inside one page, at the next address of its read
// and never more than the beats left (the checker keeps its own next address and beats
// left); a command is accepted exactly when nothing is left to cut; idle exactly when
// nothing is left or outstanding. The caller's rules, assumed in a proof and checked in
// simulation: beat-aligned addresses, a completion only for an outstanding request.

/* verilator lint_off PROCASSINIT */
/* verilator lint_off CMPCONST */  // req_beats <= MAX_BURST is constant when MAX_BURST fills BEATS_W  // checker state starts from declared values (a proof has no reset)
module asp_burst_cut_props #(
    parameter int unsigned ADDR_W = 1,
    parameter int unsigned LEN_W = 1,
    parameter int unsigned BEAT_BYTES = 1,
    parameter int unsigned PAGE_BYTES = 2,
    parameter int unsigned MAX_BURST = 1,
    parameter int unsigned MAX_OUT = 1,
    parameter int unsigned BEATS_W = 1
) (
    input logic               clk,
    input logic               rst_n,
    input logic               cmd_valid,
    input logic               cmd_ready,
    input logic [ ADDR_W-1:0] cmd_addr,
    input logic [  LEN_W-1:0] cmd_beats,
    input logic               req_valid,
    input logic               req_ready,
    input logic [ ADDR_W-1:0] req_addr,
    input logic [BEATS_W-1:0] req_beats,
    input logic               cpl,
    input logic               idle
);

  localparam int unsigned BEAT_LOG = $clog2(BEAT_BYTES);  // byte-in-beat bits
  localparam int unsigned PAGE_LOG = $clog2(PAGE_BYTES);  // byte-in-page bits
  localparam int unsigned PAGE_BEATS = PAGE_BYTES / BEAT_BYTES;

  logic seen_q = 1'b0;  // a reset has passed
  logic [7:0] out_q = '0;  // requests issued, not completed
  logic [ADDR_W-1:0] next_q = '0;  // the checker's next request address
  logic [LEN_W-1:0] left_q = '0;  // and beats left of the read
  logic live, req_fire;
  logic [PAGE_LOG:0] in_page;  // beat index in the page plus the request's beats

  assign live = rst_n && seen_q;
  assign req_fire = req_valid && req_ready;
  assign in_page = (PAGE_LOG + 1)'(req_addr[PAGE_LOG-1:0] >> BEAT_LOG) + (PAGE_LOG + 1)'(req_beats);

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      out_q  <= '0;
      next_q <= '0;
      left_q <= '0;
    end else begin
      out_q <= out_q + 8'(req_fire) - 8'(cpl);
      if (cmd_valid && cmd_ready) begin
        next_q <= cmd_addr;
        left_q <= cmd_beats;
      end else if (req_fire) begin
        next_q <= next_q + (ADDR_W'(req_beats) << BEAT_LOG);
        left_q <= left_q - LEN_W'(req_beats);
      end
    end
  end

  // checked at the clock edge: an input a testbench drives mid-cycle is seen as the
  // module samples it
  always @(posedge clk) begin
    if (live) begin
      m_aligned : assume (!cmd_valid || (cmd_addr & ADDR_W'(BEAT_BYTES - 1)) == '0);
      m_cpl_outstanding : assume (!cpl || out_q != '0);
      a_limit : assert (out_q <= 8'(MAX_OUT));
      a_cmd_ready : assert (cmd_ready == (left_q == '0));
      a_idle : assert (idle == (left_q == '0 && out_q == '0));
      if (req_valid) begin
        a_beats : assert (req_beats >= 1 && req_beats <= BEATS_W'(MAX_BURST));
        a_left : assert (LEN_W'(req_beats) <= left_q);
        a_addr : assert (req_addr == next_q);
        a_page : assert (in_page <= (PAGE_LOG + 1)'(PAGE_BEATS));
      end
      c_limit : cover (out_q == 8'(MAX_OUT) && !req_valid && left_q != '0);
      c_page_cut : cover (req_fire && in_page == (PAGE_LOG + 1)'(PAGE_BEATS));
    end
  end

  asp_stream_in_chk #(.W(ADDR_W + LEN_W)) u_cmd_chk (
      .clk, .rst_n, .valid(cmd_valid), .ready(cmd_ready), .data({cmd_addr, cmd_beats})
  );
  asp_stream_out_chk #(.W(ADDR_W + BEATS_W), .FAIR(2)) u_req_chk (
      .clk, .rst_n, .valid(req_valid), .ready(req_ready), .data({req_addr, req_beats})
  );

endmodule

bind asp_burst_cut asp_burst_cut_props #(.ADDR_W(ADDR_W), .LEN_W(LEN_W), .BEAT_BYTES(BEAT_BYTES), .PAGE_BYTES(PAGE_BYTES), .MAX_BURST(MAX_BURST), .MAX_OUT(MAX_OUT), .BEATS_W(BEATS_W)) u_props (.*);
/* verilator lint_on CMPCONST */
/* verilator lint_on PROCASSINIT */
