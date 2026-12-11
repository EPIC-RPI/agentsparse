// Module:     spa_cent
// Function:   R1 scoring: every D / 32 centroid beats (one candidate page's int8 centroid,
//             32 channels a beat, through an input register) give one score
//             (sum_g q_g) . mu_p: 32 MAC lanes (asp_mac_lanes, PIPE 1, q_sum 10 bits x mu 8 bits)
//             accumulate the page's beats lane by lane, an adder tree (asp_adder_tree)
//             adds the lanes. Scores leave in page order. clear (a frame's start)
//             restarts the beat count.
// Golden:     model/op_spa.py::cent_scores
// Latency:    the input register (1 cycle), the MAC (2 cycles) and the adder tree's STAGES
//             after a page's last beat; one beat per cycle while the score output is free
// Interfaces: frame [static]: q_sum;
//             ctrl [pulse]: clear;
//             c [stream]: c_valid, c_ready, c_data;
//             s [stream]: s_valid, s_ready, s_score
// Parameters: D, SCORE_W, G_MAX, BEAT_W
`include "mp_params.svh"
`include "params.svh"

module spa_cent #(
    parameter int unsigned D       = `D,                      // channels per head
    parameter int unsigned SCORE_W = `SCORE_W,                // bits of a score
    parameter int unsigned QS_W    = 8 + $clog2(`G_MAX + 1),  // bits of a q_sum channel
    parameter int unsigned BYTE_W  = 8                        // a centroid element (int8)
) (
    input logic              clk,
    input logic              rst_n,
    input logic              clear,
    input logic [D*QS_W-1:0] q_sum,

    input  logic                  c_valid,
    output logic                  c_ready,
    input  logic [`MP_BEAT_W-1:0] c_data,

    output logic               s_valid,
    input  logic               s_ready,
    output logic [SCORE_W-1:0] s_score
);

  localparam int unsigned LANES = `MP_BEAT_W / BYTE_W;  // centroid elements per beat
  localparam int unsigned PAGE_BEATS = D / LANES;  // beats per centroid
  localparam int unsigned CNT_W = $clog2(PAGE_BEATS + 1);  // beat-in-page bits
  localparam int unsigned ACC_W = QS_W + BYTE_W + $clog2(PAGE_BEATS + 1);  // one lane's sum
  localparam int unsigned SUM_W = ACC_W + $clog2(LANES);  // the tree's sum

  logic [CNT_W-1:0] cnt_q, cnt_d;
  logic mac_valid, mac_ready, take, i_valid, i_ready, sp_ready, rst_ni;
  logic [`MP_BEAT_W-1:0] i_data;
  logic [LANES*ACC_W-1:0] lanes;
  logic [LANES*QS_W-1:0] qchunk;
  logic [SUM_W-1:0] sum;

  asp_rst_bridge u_rst (  // registered reset of the vendored spill register (docs/library.md)
      .clk,
      .rst_n,
      .rst_ni
  );

  // the centroid beat registered on the way in: c_ready is a flip-flop, and the MAC lanes'
  // handshake starts from flip-flops (spa_route's FIFO head reached them through 8 levels)
  spill_register #(
      .T     (logic [`MP_BEAT_W-1:0]),  // one centroid beat
      .Bypass(1'b0)
  ) u_in (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(c_valid),
      .ready_o(sp_ready),
      .data_i (c_data),
      .valid_o(i_valid),
      .ready_i(i_ready),
      .data_o (i_data)
  );
  assign c_ready = sp_ready && rst_ni;  // no beat is taken before the register leaves reset
  assign take    = i_valid && i_ready;

  always_comb begin
    cnt_d = cnt_q;
    if (clear) cnt_d = '0;
    else if (take) cnt_d = (cnt_q == CNT_W'(PAGE_BEATS - 1)) ? '0 : cnt_q + CNT_W'(1);
    qchunk = '0;
    for (int unsigned j = 0; j < PAGE_BEATS; j++) begin
      if (cnt_q == CNT_W'(j)) qchunk = q_sum[j*LANES*QS_W+:LANES*QS_W];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else cnt_q <= cnt_d;
  end

  // products on DSP blocks, registered before the add (the DSP's M register)
  asp_mac_lanes #(
      .N    (LANES),
      .AW   (QS_W),
      .BW   (BYTE_W),
      .ACC_W(ACC_W),
      .DSP  (1'b1),
      .PIPE (1)
  ) u_mac (
      .clk,
      .rst_n,
      .in_valid (i_valid),
      .in_ready (i_ready),
      .in_a     (qchunk),
      .in_b     (i_data),
      .in_first (cnt_q == '0),
      .in_last  (cnt_q == CNT_W'(PAGE_BEATS - 1)),
      .out_valid(mac_valid),
      .out_ready(mac_ready),
      .out_acc  (lanes)
  );

  asp_adder_tree #(
      .N(LANES),
      .W(ACC_W)
  ) u_tree (
      .clk,
      .rst_n,
      .in_valid (mac_valid),
      .in_ready (mac_ready),
      .in_data  (lanes),
      .out_valid(s_valid),
      .out_ready(s_ready),
      .out_sum  (sum)
  );

  // |score| < 2^(SCORE_W-1): the top bits are sign; a sum no wider than SCORE_W (D = 64 at
  // G_MAX = 1, the proof's point) is sign-extended
  if (SUM_W > SCORE_W) begin : gen_trunc
    assign s_score = sum[SCORE_W-1:0];
    logic unused;
    assign unused = &{1'b0, sum[SUM_W-1:SCORE_W]};
  end else begin : gen_ext
    assign s_score = SCORE_W'($signed(sum));
  end

endmodule : spa_cent
