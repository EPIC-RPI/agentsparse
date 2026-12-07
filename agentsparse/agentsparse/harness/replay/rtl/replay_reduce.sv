// Module:     replay_reduce
// Function:   Reduction of one weight row: a registered binary adder tree (the library's
//             asp_adder_tree) sums the LANES products of a chunk exactly, and an
//             ACC_W-bit accumulator adds the chunk sums from the row's first chunk to its
//             last, then presents the dot product. When
//             ACC_W is narrower than RP_ACC_EXACT_W (the width of the longest row's exact
//             sum) every add saturates to the ACC_W range; otherwise no add can overflow
//             and the add is plain (no saturation logic is built).
// Golden:     model/replay.py::reduce_chunks
// Latency:    2 cycles from the last chunk's products to res_valid (tree register,
//             accumulator register)
// Interfaces: in_valid + in_first/in_last/in_row + in_prod (valid only, no stall; product i
//             in bits [i*PW +: PW]); res_valid + res_row + res_data (valid only, one pulse
//             per weight row)
// Parameters: RP_LANES, RP_PW, RP_SUM_W, RP_ACC_W, RP_ACC_EXACT_W, RP_RES_AW
//             (replay_params.svh macros)
`include "replay_params.svh"

module replay_reduce (
    input logic clk,
    input logic rst_n,

    input logic                        in_valid,
    input logic                        in_first,
    input logic                        in_last,
    input logic [      `RP_RES_AW-1:0] in_row,
    input logic [`RP_LANES*`RP_PW-1:0] in_prod,

    output logic                  res_valid,
    output logic [`RP_RES_AW-1:0] res_row,
    output logic [ `RP_ACC_W-1:0] res_data
);

  localparam int LANES = `RP_LANES;  // products per chunk (power of two)
  localparam int PW = `RP_PW;  // product bits
  localparam int SUM_W = `RP_SUM_W;  // tree sum bits: PW + log2(LANES), never overflows
  localparam int ACC_W = `RP_ACC_W;  // accumulator bits
  localparam bit SAT = ACC_W < `RP_ACC_EXACT_W;  // an add can overflow: saturate each add
  localparam int LEVELS = $clog2(LANES);  // adder levels of the tree

  // Stage 1: chunk sum, by the library's adder tree (all LEVELS adds, then one register);
  // it never stalls here (out_ready high), so its in_ready is always high.
  localparam int R = (LEVELS > 0) ? LEVELS : 1;  // adder levels per register: all of them
  logic sum_valid_q, tree_ready;
  logic sum_first_q, sum_first_d, sum_last_q, sum_last_d;
  logic [`RP_RES_AW-1:0] sum_row_q, sum_row_d;
  logic [SUM_W-1:0] sum_q;

  asp_adder_tree #(
      .N(LANES),
      .W(PW),
      .R(R)
  ) u_tree (
      .clk,
      .rst_n,
      .in_valid,
      .in_ready (tree_ready),
      .in_data  (in_prod),
      .out_valid(sum_valid_q),
      .out_ready(1'b1),
      .out_sum  (sum_q)
  );

  // Stage 2: accumulator and result.
  logic [ACC_W-1:0] acc_q, acc_d;
  logic [ACC_W-1:0] acc_next;  // running sum plus this chunk's sum (saturated when SAT)
  logic res_valid_q, res_valid_d;
  logic [`RP_RES_AW-1:0] res_row_q, res_row_d;

  // The accumulator's add: plain when no row can overflow ACC_W, else saturating.
  if (SAT) begin : g_sat
    localparam int WIDE_W = (ACC_W > SUM_W ? ACC_W : SUM_W) + 1;  // one add, never overflows
    localparam logic [WIDE_W-1:0] ONE = WIDE_W'(1);
    localparam logic [WIDE_W-1:0] ACC_MAX = (ONE << (ACC_W - 1)) - ONE;  // largest value
    localparam logic [WIDE_W-1:0] ACC_MIN = -(ONE << (ACC_W - 1));  // smallest value
    logic [WIDE_W-1:0] wide;  // the add at full width
    always_comb begin
      wide = WIDE_W'($signed(sum_first_q ? '0 : acc_q)) + WIDE_W'($signed(sum_q));
      if ($signed(wide) > $signed(ACC_MAX)) acc_next = ACC_MAX[ACC_W-1:0];
      else if ($signed(wide) < $signed(ACC_MIN)) acc_next = ACC_MIN[ACC_W-1:0];
      else acc_next = wide[ACC_W-1:0];
    end
  end else begin : g_exact
    assign acc_next = (sum_first_q ? '0 : acc_q) + ACC_W'($signed(sum_q));
  end

  always_comb begin
    sum_first_d = in_first;
    sum_last_d  = in_last;
    sum_row_d   = in_row;
    // The first chunk of a row starts from zero; others add to the running sum.
    acc_d       = acc_q;
    if (sum_valid_q) acc_d = acc_next;
    res_valid_d = sum_valid_q && sum_last_q;
    res_row_d   = sum_row_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      res_valid_q <= 1'b0;
    end else begin
      res_valid_q <= res_valid_d;
    end
  end

  always_ff @(posedge clk) begin
    sum_first_q <= sum_first_d;
    sum_last_q  <= sum_last_d;
    sum_row_q   <= sum_row_d;
    acc_q       <= acc_d;
    res_row_q   <= res_row_d;
  end

  assign res_valid = res_valid_q;
  assign res_row   = res_row_q;
  assign res_data  = acc_q;

  logic unused;  // the tree's in_ready: always high, nothing stalls it
  assign unused = tree_ready;

endmodule : replay_reduce
