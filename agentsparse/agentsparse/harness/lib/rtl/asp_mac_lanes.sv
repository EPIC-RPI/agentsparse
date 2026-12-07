// Module:     asp_mac_lanes
// Function:   N lanes of signed multiply-accumulate: each accepted beat adds a[i] * b[i]
//             to lane i's ACC_W-bit accumulator (two's complement, wrapping), or starts
//             it when in_first is set; a beat with in_last presents every lane's sum on
//             the output. Any lane count N >= 1; PIPE registered stages before the add.
//             The accumulators have no reset: the first beat after reset carries in_first.
// Golden:     model/asp_mac_lanes.py::mac_lanes
// Latency:    1 + PIPE cycles from the accepted last beat to out_valid; one beat per
//             cycle while no sum waits on the output
// Interfaces: in [stream]: in_valid, in_ready, in_a, in_b, in_first, in_last (lane i in
//               bits [i*AW +: AW] of in_a and [i*BW +: BW] of in_b);
//             out [stream]: out_valid, out_ready, out_acc (lane i in [i*ACC_W +: ACC_W])
// Parameters: none (module parameters N, AW, BW, ACC_W, DSP, PIPE, set by each instance)
//
// Lifted from the MAC lanes written six times in the studies and harnesses;
// the lane count is a loop bound, never a multiple the code assumes. DSP = 1 asks Vivado
// to map each product to a DSP block (a vendor attribute, allowed here only, the
// library); DSP = 0 leaves the choice to the tool (int8 products then become LUTs).
// PIPE = 0: operands, multiply and add in one cycle. PIPE = 1: the product registered
// before the add (a DSP48E2's M register). PIPE = 2: the operands registered too (its
// A/B registers), so no path runs from the input through the multiplier into the
// accumulator. Each stage is an elastic register: it takes a beat while the stage after
// it can, and the ready path runs back through the stages in the same cycle. With a
// stage (PIPE >= 1) the output is the accumulator itself (no result register: N * ACC_W
// flops fewer, and multiply, add and sum fit one DSP48E2 per lane); out_acc is then the
// running sum while out_valid is low, and the row's sum while it is high.

module asp_mac_lanes #(
    parameter int unsigned N = 8,  // lanes, any count >= 1
    parameter int unsigned AW = 8,  // operand a bits (signed)
    parameter int unsigned BW = 8,  // operand b bits (signed)
    parameter int unsigned ACC_W = 32,  // accumulator bits per lane
    parameter bit DSP = 1'b0,  // 1: products on DSP blocks (Vivado use_dsp)
    parameter int unsigned PIPE = 0  // registered stages before the add: 0, 1 or 2
) (
    input logic clk,
    input logic rst_n,

    input  logic            in_valid,
    output logic            in_ready,
    input  logic [N*AW-1:0] in_a,
    input  logic [N*BW-1:0] in_b,
    input  logic            in_first,
    input  logic            in_last,

    output logic               out_valid,
    input  logic               out_ready,
    output logic [N*ACC_W-1:0] out_acc
);

  localparam int unsigned PW = AW + BW;  // product bits

  // the beat at the multiplier (x_*) and at the add (s_*); s_take: the add takes it
  logic x_valid, x_ready, x_first, x_last;
  logic s_valid, s_ready, s_first, s_last, s_take;
  logic out_valid_d, out_valid_q;
  assign s_ready = !out_valid_q || out_ready;
  assign s_take  = s_valid && s_ready;

  // operand stage (PIPE = 2): x_en, the stage takes the input's beat (or a bubble)
  /* verilator lint_off UNUSEDSIGNAL */  // x_en, m_en: read only by stages PIPE builds
  logic x_en, m_en;
  /* verilator lint_on UNUSEDSIGNAL */
  if (PIPE >= 2) begin : g_xreg
    logic x_v_q, x_first_q, x_last_q;
    assign in_ready = !x_v_q || x_ready;
    assign x_en     = in_ready;
    always_ff @(posedge clk) begin
      if (!rst_n) x_v_q <= 1'b0;
      else if (x_en) x_v_q <= in_valid;
    end
    always_ff @(posedge clk) begin
      if (x_en) x_first_q <= in_first;
      if (x_en) x_last_q <= in_last;
    end
    assign {x_valid, x_first, x_last} = {x_v_q, x_first_q, x_last_q};
  end else begin : g_xwire
    assign in_ready                   = x_ready;
    assign x_en                       = 1'b0;
    assign {x_valid, x_first, x_last} = {in_valid, in_first, in_last};
  end

  // product stage (PIPE >= 1): m_en, the stage takes the multiplier's beat
  if (PIPE >= 1) begin : g_mreg
    logic m_v_q, m_first_q, m_last_q;
    assign x_ready = !m_v_q || s_ready;
    assign m_en    = x_ready;
    always_ff @(posedge clk) begin
      if (!rst_n) m_v_q <= 1'b0;
      else if (m_en) m_v_q <= x_valid;
    end
    always_ff @(posedge clk) begin
      if (m_en) m_first_q <= x_first;
      if (m_en) m_last_q <= x_last;
    end
    assign {s_valid, s_first, s_last} = {m_v_q, m_first_q, m_last_q};
  end else begin : g_mwire
    assign x_ready = s_ready;
    assign m_en    = 1'b0;
    assign {s_valid, s_first, s_last} = {x_valid, x_first, x_last};
  end

  for (genvar i = 0; i < N; i++) begin : g_lane
    logic signed [AW-1:0] a_in, a;  // this lane's operands: input, at the multiplier
    logic signed [BW-1:0] b_in, b;
    logic signed [PW-1:0] p, s_p;  // the product; the product at the add
    logic signed [ACC_W-1:0] acc_d, acc_q, acc_base;  // running sum; what it adds to
    assign a_in = in_a[i*AW+:AW];
    assign b_in = in_b[i*BW+:BW];
    if (PIPE >= 2) begin : g_xd
      logic signed [AW-1:0] a_q;
      logic signed [BW-1:0] b_q;
      always_ff @(posedge clk) begin
        if (x_en) a_q <= a_in;
        if (x_en) b_q <= b_in;
      end
      assign a = a_q;
      assign b = b_q;
    end else begin : g_xd_wire
      assign a = a_in;
      assign b = b_in;
    end
    if (DSP) begin : g_dsp
      // asp-vendor: steer the lane's product onto a DSP48E2 (Vivado maps int8 to LUTs)
      (* use_dsp = "yes" *) logic signed [PW-1:0] prod;
      assign prod = a * b;
      assign p = prod;
    end else begin : g_lut
      assign p = a * b;  // full width: PW = AW + BW bits hold every product
    end
    if (PIPE >= 1) begin : g_md
      logic signed [PW-1:0] p_q;
      always_ff @(posedge clk) begin
        if (m_en) p_q <= p;
      end
      assign s_p = p_q;
    end else begin : g_md_wire
      assign s_p = p;
    end
    always_comb begin
      acc_d = acc_q;
      // A signed add of two signed operands, so the language widens (or, ACC_W < PW,
      // cuts) the product: Vivado then folds multiply, product register and accumulator
      // into one DSP48E2 per lane (P = (first ? 0 : P) + M). The explicit cast
      // ACC_W'(s_p) computes the same bits but mapped each lane to two DSPs, a multiplier
      // and an accumulator fed through A:B (2026-11-23, measured). acc_base keeps the
      // add signed: a conditional with the unsigned '0 in it would be unsigned, and the
      // product would then be zero-extended.
      acc_base = s_first ? '0 : acc_q;
      // the language widens s_p (one DSP per lane, above)
      /* verilator lint_off WIDTHEXPAND */
      // ACC_W < AW + BW: the sum wraps at ACC_W bits, as the golden function's does
      /* verilator lint_off WIDTHTRUNC */
      if (s_take) acc_d = acc_base + s_p;
      /* verilator lint_on WIDTHTRUNC */
      /* verilator lint_on WIDTHEXPAND */
    end
    always_ff @(posedge clk) begin
      acc_q <= acc_d;
    end
    if (PIPE >= 1) begin : g_out_acc
      // the add takes no beat while a sum waits (s_ready), so the accumulator holds the
      // sum until it is taken: it is the output, and a DSP's P register holds it
      assign out_acc[i*ACC_W+:ACC_W] = acc_q;
    end else begin : g_out_res
      logic [ACC_W-1:0] res_d, res_q;  // sum presented on the output
      assign res_d = (s_take && s_last) ? acc_d : res_q;
      always_ff @(posedge clk) begin
        res_q <= res_d;
      end
      assign out_acc[i*ACC_W+:ACC_W] = res_q;
    end
  end

  always_comb begin
    out_valid_d = out_valid_q;
    if (out_ready) out_valid_d = 1'b0;
    if (s_take && s_last) out_valid_d = 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) out_valid_q <= 1'b0;
    else out_valid_q <= out_valid_d;
  end

  assign out_valid = out_valid_q;

  if (N < 1 || AW < 1 || BW < 1 || ACC_W < 1 || PIPE > 2) begin : gen_check
    $error("asp_mac_lanes: N, AW, BW and ACC_W must be >= 1, PIPE 0, 1 or 2");
  end

endmodule
