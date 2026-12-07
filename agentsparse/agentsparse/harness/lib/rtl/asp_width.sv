// Module:     asp_width
// Function:   Re-cuts a framed stream from IN_W-bit to OUT_W-bit words, lane 0 in the low
//             bits: packs K = OUT_W/IN_W words into one (a frame's partial last word is
//             zero-filled), serialises one word into K = IN_W/OUT_W, or wires through.
// Golden:     model/asp_width.py::adapt
// Latency:    packing: 1 cycle from the word that completes an output word to out_valid;
//             serialising and equal widths: combinational
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_last (last = end of frame);
//             out [stream]: out_valid, out_ready, out_data, out_last
// Parameters: none (module parameters IN_W and OUT_W, one a multiple of the other)

module asp_width #(
    parameter int unsigned IN_W  = 256,  // input word bits
    parameter int unsigned OUT_W = 256   // output word bits
) (
    input logic clk,
    input logic rst_n,

    input  logic            in_valid,
    output logic            in_ready,
    input  logic [IN_W-1:0] in_data,
    input  logic            in_last,

    output logic             out_valid,
    input  logic             out_ready,
    output logic [OUT_W-1:0] out_data,
    output logic             out_last
);

  if (OUT_W % IN_W != 0 && IN_W % OUT_W != 0) begin : gen_check_widths
    $error("asp_width: one width must be a multiple of the other");
  end

  if (OUT_W == IN_W) begin : gen_wire
    assign out_valid = in_valid;
    assign in_ready  = out_ready;
    assign out_data  = in_data;
    assign out_last  = in_last;
    logic unused;
    assign unused = &{1'b0, clk, rst_n};

  end else if (OUT_W > IN_W) begin : gen_pack
    localparam int unsigned K = OUT_W / IN_W;  // input words per output word
    localparam int unsigned LANE_W = $clog2(K);  // lane index bits

    logic [LANE_W-1:0] lane_q, lane_d;  // lane the next input word fills
    logic [OUT_W-1:0] acc_q, acc_d;  // lanes collected so far (0..K-2; lane K-1 unused)
    logic [OUT_W-1:0] out_q, out_d;
    logic ov_q, ov_d, ol_q, ol_d;  // output word held, and it ends the frame
    logic closes, in_fire;
    logic [OUT_W-1:0] word;  // the output word this input completes

    assign closes = (lane_q == LANE_W'(K - 1)) || in_last;
    // Ready whenever the output word is free or leaving (not only when this word would
    // close one): keeps in_last, a comparison in most units, off the ready path.
    assign in_ready = !ov_q || out_ready;
    assign in_fire = in_valid && in_ready;
    assign out_valid = ov_q;
    assign out_data = out_q;
    assign out_last = ol_q;

    always_comb begin
      for (int unsigned j = 0; j < K; j++) begin
        if (j < int'(lane_q)) word[IN_W*j+:IN_W] = acc_q[IN_W*j+:IN_W];
        else if (j == int'(lane_q)) word[IN_W*j+:IN_W] = in_data;
        else word[IN_W*j+:IN_W] = '0;
      end
    end

    always_comb begin
      lane_d = lane_q;
      acc_d  = acc_q;
      out_d  = out_q;
      ov_d   = ov_q && !out_ready;
      ol_d   = ol_q;
      if (in_fire && closes) begin
        out_d  = word;
        ov_d   = 1'b1;
        ol_d   = in_last;
        lane_d = '0;
      end else if (in_fire) begin
        // One constant-offset write per lane, not acc_d[IN_W*lane_q+:IN_W]: a part-select
        // at a variable offset makes yosys synth_xilinx build a barrel shifter (4,097 LUT
        // for 256 -> 512, against 258 in Vivado); the lane loop is a K-way decode.
        for (int unsigned j = 0; j < K; j++) begin
          if (j == int'(lane_q)) acc_d[IN_W*j+:IN_W] = in_data;
        end
        lane_d = lane_q + LANE_W'(1);
      end
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        lane_q <= '0;
        acc_q  <= '0;
        out_q  <= '0;
        ov_q   <= 1'b0;
        ol_q   <= 1'b0;
      end else begin
        lane_q <= lane_d;
        acc_q  <= acc_d;
        out_q  <= out_d;
        ov_q   <= ov_d;
        ol_q   <= ol_d;
      end
    end

  end else begin : gen_serial
    localparam int unsigned K = IN_W / OUT_W;  // output words per input word
    localparam int unsigned LANE_W = $clog2(K);  // lane index bits

    logic [LANE_W-1:0] lane_q, lane_d;  // lane of the input word leaving now
    logic at_end, out_fire;

    assign at_end = (lane_q == LANE_W'(K - 1));
    assign out_valid = in_valid;
    assign out_data = in_data[OUT_W*lane_q+:OUT_W];
    assign out_last = in_last && at_end;
    assign in_ready = out_ready && at_end;
    assign out_fire = out_valid && out_ready;

    always_comb begin
      lane_d = lane_q;
      if (out_fire) lane_d = at_end ? '0 : lane_q + LANE_W'(1);
    end

    always_ff @(posedge clk) begin
      if (!rst_n) lane_q <= '0;
      else lane_q <= lane_d;
    end
  end

endmodule : asp_width
