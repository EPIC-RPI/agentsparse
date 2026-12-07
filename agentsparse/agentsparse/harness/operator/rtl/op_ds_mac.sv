// Module:     op_ds_mac
// Function:   The datapath of op_dense_small: holds one input beat (32 int8 activations),
//             multiplies activation i by weight beat i (column i: one int8 weight per
//             output lane) and accumulates into 32 int32 lanes (the library's
//             asp_mac_lanes, the activation broadcast to every lane), and after a frame's
//             last column streams the lane sums out as DS_OUT_BEATS output beats. With the
//             bias flag the first response beats of a call are the bias, added to every
//             frame's sums on the way out (the same int32 result: two's complement wraps
//             alike).
// Golden:     model/dense_small.py::dense_small
// Latency:    weight beat -> operand registers 1 cycle -> MAC lanes 1 cycle (product and
//             sum); the frame's output starts 2 cycles after its last column and takes
//             DS_OUT_BEATS beats
// Interfaces: start (pulse), bias (stable for the call); in_valid/in_ready/in_data/
//             in_last (activations); rsp_valid/rsp_ready/rsp_data (bias, then weight
//             beats, in order); out_valid/out_ready/out_data/out_last (int32 results);
//             bias_loaded (level: the bias has arrived, or the call has none);
//             frame_done (pulse: a frame's last output beat left)
// Parameters: BEAT_W, OUT_W, DS_LANES, DS_ACC_W, DS_OUT_BEATS, DS_ELEM_W
`include "mp_params.svh"
`include "op_params.svh"

module op_ds_mac (
    input logic clk,
    input logic rst_n,

    input logic start,
    input logic bias,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,

    output logic bias_loaded,
    output logic frame_done
);

  localparam int unsigned L = `OP_DS_LANES;  // output lanes = int8 weights per beat
  localparam int unsigned AW = `OP_DS_ACC_W;  // accumulator bits
  localparam int unsigned NOB = `OP_DS_OUT_BEATS;  // output (and bias) beats per frame
  localparam int unsigned COL_W = $clog2(L);  // column inside the held input beat
  localparam int unsigned OB_W = $clog2(NOB + 1);  // output / bias beat index
  localparam int unsigned EW = `OP_DS_ELEM_W;  // bits of an activation or a weight (int8)
  localparam bit MAC_DSP = 1'b0;  // asp_mac_lanes DSP option (products on DSP blocks)

  logic [`MP_BEAT_W-1:0] x_q, x_d;  // the held activations
  logic x_valid_q, x_valid_d, x_last_q, x_last_d;
  logic [COL_W-1:0] col_q, col_d;
  logic [EW-1:0] sx_q, sx_d;  // stage 0: the column's activation (col_q's)
  logic [`MP_BEAT_W-1:0] w_q, w_d;  // stage 0: the column's weights
  logic v0_q, v0_d, first0_q, first0_d, end0_q, end0_d;  // stage 0: a column, its place
  logic first_q, first_d;  // the next weight beat is its frame's first column
  logic [L-1:0][AW-1:0] bias_q, bias_d;  // packed: lane j at [AW*j +: AW]
  logic [OB_W-1:0] ob_q, ob_d, bcnt_q, bcnt_d;  // output beat; bias beats received
  logic hold_q, hold_d;  // a frame's last column is in flight: take no more weights
  logic bias_en_q, bias_en_d, loading, w_fire, b_fire, x_fire, o_fire, frame_col_end;
  logic mac_ready, sums_valid;
  logic [L*AW-1:0] sums;  // the frame's lane sums (lane j at [AW*j +: AW])

  assign bias_loaded   = !bias_en_q || (bcnt_q == OB_W'(NOB));
  assign loading       = bias_en_q && (bcnt_q != OB_W'(NOB));
  assign in_ready      = !x_valid_q;
  assign rsp_ready     = loading || (x_valid_q && !hold_q);
  assign b_fire        = rsp_valid && rsp_ready && loading;
  assign w_fire        = rsp_valid && rsp_ready && !loading;
  assign x_fire        = in_valid && in_ready;
  assign frame_col_end = (col_q == COL_W'(L - 1)) && x_last_q;
  assign out_valid     = sums_valid;
  assign out_last      = (ob_q == OB_W'(NOB - 1));
  assign o_fire        = out_valid && out_ready;
  assign frame_done    = o_fire && out_last;

  // The frame's output beats: lane sums plus the bias (zero without the bias flag).
  always_comb begin
    for (int unsigned j = 0; j < L / NOB; j++) begin
      out_data[AW*j+:AW] = sums[AW*(int'(ob_q)*(L/NOB)+j)+:AW]
          + bias_q[int'(ob_q)*(L/NOB)+j];
    end
  end

  // The lanes take one column per cycle from the stage-0 registers. Their output holds
  // a frame's sums until the last output beat; no column reaches them meanwhile (hold_q
  // stops the weights until then), so mac_ready is high whenever v0_q is.
  asp_mac_lanes #(
      .N    (L),
      .AW   (EW),
      .BW   (EW),
      .ACC_W(AW),
      .DSP  (MAC_DSP)
  ) u_lanes (
      .clk,
      .rst_n,
      .in_valid (v0_q),
      .in_ready (mac_ready),
      .in_a     ({L{sx_q}}),
      .in_b     (w_q),
      .in_first (first0_q),
      .in_last  (end0_q),
      .out_valid(sums_valid),
      .out_ready(o_fire && out_last),
      .out_acc  (sums)
  );

  always_comb begin
    x_d = x_q;
    x_valid_d = x_valid_q;
    x_last_d = x_last_q;
    col_d = col_q;
    sx_d = x_q[EW*col_q+:EW];
    w_d = rsp_data;
    v0_d = w_fire;
    first0_d = first_q;
    end0_d = w_fire && frame_col_end;
    first_d = first_q;
    bias_d = bias_q;
    ob_d = ob_q;
    bcnt_d = bcnt_q + OB_W'(b_fire);
    hold_d = hold_q || (w_fire && frame_col_end);
    bias_en_d = bias_en_q;
    if (x_fire) begin
      x_d = in_data;
      x_valid_d = 1'b1;
      x_last_d = in_last;
    end
    if (w_fire) begin
      col_d = col_q + COL_W'(1);
      first_d = frame_col_end;  // the next column starts the next frame
      if (col_q == COL_W'(L - 1)) x_valid_d = 1'b0;
    end
    if (b_fire) bias_d[int'(bcnt_q)*(L/NOB)+:(L/NOB)] = rsp_data;
    if (end0_q) ob_d = '0;
    if (o_fire) begin
      ob_d = ob_q + OB_W'(1);
      if (out_last) hold_d = 1'b0;
    end
    if (start) begin
      bias_d = '0;
      bcnt_d = '0;
      bias_en_d = bias;
      first_d = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      x_valid_q <= 1'b0;
      col_q <= '0;
      v0_q <= 1'b0;
      end0_q <= 1'b0;
      first_q <= 1'b1;
      hold_q <= 1'b0;
      bcnt_q <= '0;
      bias_en_q <= 1'b0;
    end else begin
      x_valid_q <= x_valid_d;
      col_q <= col_d;
      v0_q <= v0_d;
      end0_q <= end0_d;
      first_q <= first_d;
      hold_q <= hold_d;
      bcnt_q <= bcnt_d;
      bias_en_q <= bias_en_d;
    end
  end

  always_ff @(posedge clk) begin  // data registers: no reset needed
    x_q <= x_d;
    x_last_q <= x_last_d;
    sx_q <= sx_d;
    w_q <= w_d;
    first0_q <= first0_d;
    bias_q <= bias_d;
    ob_q <= ob_d;
  end

  logic unused;
  assign unused = &{1'b0, mac_ready};

endmodule : op_ds_mac
