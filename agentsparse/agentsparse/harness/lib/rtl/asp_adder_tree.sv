// Module:     asp_adder_tree
// Function:   Exact signed sum of N inputs of W bits by a binary adder tree (an odd
//             entry passes to the next level unchanged, so any N >= 1 works), with a
//             register after every R levels and at the output; the whole pipeline
//             stalls while the output is held.
// Golden:     model/asp_adder_tree.py::adder_tree
// Latency:    STAGES cycles from an accepted input to its sum, STAGES = max(1,
//             ceil(clog2(N) / R)); one sum per cycle when the output is not stalled
// Interfaces: in [stream]: in_valid, in_ready, in_data (input i in bits [i*W +: W]);
//             out [stream]: out_valid, out_ready, out_sum (W + clog2(N) bits, signed)
// Parameters: none (module parameters N, W, R, set by each instance)
//
// Lifted from the replay harness's power-of-two tree (replay_reduce.sv), generalised to
// any N; a copied fan-4 tree that needed N % 16 == 0 (a study's as_dot) is what this
// replaces.

module asp_adder_tree #(
    parameter int unsigned N = 8,  // inputs, any count >= 1
    parameter int unsigned W = 8,  // input bits (signed)
    parameter int unsigned R = 2,  // adder levels between registers, >= 1
    localparam int unsigned LEVELS = (N > 1) ? $clog2(N) : 0,  // adder levels
    localparam int unsigned SW = W + LEVELS,  // sum bits: never overflows
    localparam int unsigned STAGES = (LEVELS == 0) ? 1 : (LEVELS + R - 1) / R  // registers
) (
    input logic clk,
    input logic rst_n,

    input  logic           in_valid,
    output logic           in_ready,
    input  logic [N*W-1:0] in_data,

    output logic          out_valid,
    input  logic          out_ready,
    output logic [SW-1:0] out_sum
);

  // Entries at level l: ceil(N / 2^l).
  function automatic int unsigned count_at(int unsigned l);
    // yosys' parser rejects `return (...) >> l;` (a parenthesis right after return)
    count_at = (N + (1 << l) - 1) >> l;
  endfunction

  // The pipeline advances when its output register is empty or being read.
  logic adv;
  assign adv      = !out_valid || out_ready;
  assign in_ready = adv;

  logic [STAGES-1:0] valid_d, valid_q;  // stage k holds a sum in flight

  // Level l: combinational sums of level l-1, registered when l is a stage boundary (a
  // multiple of R, or the last level).
  for (genvar l = 0; l <= LEVELS; l++) begin : g_lvl
    localparam int unsigned CNT = count_at(l);  // entries at this level
    localparam bit REG = (l == LEVELS) || (l > 0 && l % R == 0);  // registered level
    logic [SW-1:0] s[CNT];  // this level's values (after its register when REG)
    logic [SW-1:0] c[CNT];  // this level's values before its register
    for (genvar i = 0; i < CNT; i++) begin : g_ent
      if (l == 0) begin : g_leaf
        assign c[i] = SW'($signed(in_data[i*W+:W]));
      end else if (2 * i + 1 < count_at(l - 1)) begin : g_add
        assign c[i] = g_lvl[l-1].s[2*i] + g_lvl[l-1].s[2*i+1];
      end else begin : g_pass
        assign c[i] = g_lvl[l-1].s[2*i];
      end
      if (REG) begin : g_reg
        logic [SW-1:0] sum_d, sum_q;
        assign sum_d = adv ? c[i] : sum_q;
        always_ff @(posedge clk) sum_q <= sum_d;
        assign s[i] = sum_q;
      end else begin : g_wire
        assign s[i] = c[i];
      end
    end
  end

  // Valid bits, one per register stage, shifted when the pipeline advances.
  if (STAGES == 1) begin : g_v1
    assign valid_d = adv ? in_valid : valid_q;
  end else begin : g_vn
    assign valid_d = adv ? {valid_q[STAGES-2:0], in_valid} : valid_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) valid_q <= '0;
    else valid_q <= valid_d;
  end

  assign out_valid = valid_q[STAGES-1];
  assign out_sum   = g_lvl[LEVELS].s[0];

  if (N < 1 || W < 1 || R < 1) begin : gen_check
    $error("asp_adder_tree: N, W and R must be >= 1");
  end

endmodule
