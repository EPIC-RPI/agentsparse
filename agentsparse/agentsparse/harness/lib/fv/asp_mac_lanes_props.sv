// Properties: asp_mac_lanes (asp prove --library asp_mac_lanes; live assertions in every
//             simulation that instantiates it). Ported from an earlier bounded check
//             (fv_asp_mac_lanes.sv, 24 cycles) to a proof.
// prove:      N=2 AW=3 BW=3 ACC_W=8
// prove:      N=3 AW=2 BW=4 ACC_W=6
// prove:      N=2 AW=3 BW=3 ACC_W=8 PIPE=1
// prove:      N=2 AW=3 BW=3 ACC_W=8 PIPE=2
// prove:      N=3 AW=2 BW=4 ACC_W=6 PIPE=2 DSP=1
//
// Both streams keep the valid/ready contract; a beat is accepted within three cycles when
// the output side withholds ready at most two; one output word per accepted last beat:
// at most PIPE + 1 of them outstanding (one per registered stage and one waiting), a word
// only after its last beat, and none held back for more than PIPE cycles while the output
// is idle (PIPE = 0: exactly one word per last beat, presented the cycle after it).

module asp_mac_lanes_props #(
    parameter int unsigned IW = 1,  // input payload bits (a, b, first, last)
    parameter int unsigned OW = 1,  // output payload bits
    parameter int unsigned PIPE = 0  // the cell's registered stages before the add
) (
    input logic          clk,
    input logic          rst_n,
    input logic          in_valid,
    input logic          in_ready,
    input logic [IW-1:0] in_payload,
    input logic          in_last,
    input logic          out_valid,
    input logic          out_ready,
    input logic [OW-1:0] out_acc
);

  localparam int unsigned CW = 3;  // counters: saturate at 7, above every bound checked
  localparam logic [CW-1:0] TOP = '1;
  localparam logic [CW-1:0] MOST = CW'(PIPE + 1);  // words outstanding at most
  localparam logic [CW-1:0] WAIT = CW'(PIPE);  // idle cycles a word may be held back

  logic [CW-1:0] pending_q;  // last beats accepted, words not yet delivered
  logic [CW-1:0] held_q;  // cycles a word has been pending with the output idle
  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed: the counters are defined
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) seen_q <= seen_q || !rst_n;
  always_ff @(posedge clk) begin
    if (!rst_n) pending_q <= '0;
    else if (pending_q != TOP)
      pending_q <= pending_q + CW'(in_valid && in_ready && in_last) - CW'(out_valid && out_ready);
  end
  always_ff @(posedge clk) begin
    if (!rst_n) held_q <= '0;
    else if (pending_q == '0 || out_valid) held_q <= '0;
    else if (held_q != TOP) held_q <= held_q + 1'b1;
  end

  always_comb begin
    if (rst_n && seen_q) begin
      a_bounded : assert (pending_q <= MOST);
      a_word_after_last : assert (!out_valid || pending_q != '0);
      a_word_not_held : assert (held_q <= WAIT);
    end
  end

  asp_stream_in_chk #(.W(IW), .WAIT(3)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_payload)
  );
  asp_stream_out_chk #(.W(OW), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_acc)
  );

endmodule

bind asp_mac_lanes asp_mac_lanes_props #(
    .IW(N * (AW + BW) + 2), .OW(N * ACC_W), .PIPE(PIPE)
) u_props (
    .clk, .rst_n, .in_valid, .in_ready, .in_payload({in_a, in_b, in_first, in_last}),
    .in_last, .out_valid, .out_ready, .out_acc);
