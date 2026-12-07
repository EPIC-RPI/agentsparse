// Module:     st_passthrough
// Function:   The stream baseline unit: a registered skid stage (one output register and
//             one skid register, so in_ready is a register and one word per cycle passes),
//             the library's asp_width re-cutting IN_W words to OUT_W words, and when it
//             packs, a 2-word asp_fifo after it.
// Golden:     model/passthrough.py::run
// Golden-timing: model/passthrough.py::cycles
// Latency:    1 cycle from an input handshake to out_valid (3 when packing: asp_width's
//             register and the FIFO's)
// Interfaces: config [static]: cfg_user (unused);
//             in [stream]: in_valid, in_ready, in_data, in_last (stream in, IN_W);
//             out [stream]: out_valid, out_ready, out_data, out_last (stream out, OUT_W)
// Parameters: IN_W, OUT_W, CFG_W
`include "st_params.svh"

module st_passthrough (
    input logic clk,
    input logic rst_n,

    input logic [`ST_CFG_W-1:0] cfg_user,

    input  logic                in_valid,
    output logic                in_ready,
    input  logic [`ST_IN_W-1:0] in_data,
    input  logic                in_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`ST_OUT_W-1:0] out_data,
    output logic                 out_last
);

  localparam int unsigned OUT_FIFO_DEPTH = 2;  // packed words buffered (packing only)

  logic ov_q, ov_d, ol_q, ol_d;  // output register: holds a word, it ends the frame
  logic [`ST_IN_W-1:0] od_q, od_d;
  logic sv_q, sv_d, sl_q, sl_d;  // skid register: a word taken while the output stalled
  logic [`ST_IN_W-1:0] sd_q, sd_d;
  logic cut_ready;  // asp_width takes the output register's word
  logic in_fire, main_free;

  assign in_ready  = !sv_q;  // a register: never a function of out_ready
  assign in_fire   = in_valid && in_ready;
  assign main_free = !ov_q || cut_ready;  // the output register is empty or leaving

  always_comb begin
    ov_d = ov_q;
    od_d = od_q;
    ol_d = ol_q;
    sv_d = sv_q;
    sd_d = sd_q;
    sl_d = sl_q;
    if (main_free && sv_q) begin  // the skid word moves up; no input this cycle
      ov_d = 1'b1;
      od_d = sd_q;
      ol_d = sl_q;
      sv_d = 1'b0;
    end else if (main_free) begin
      ov_d = in_fire;
      if (in_fire) begin
        od_d = in_data;
        ol_d = in_last;
      end
    end else if (in_fire) begin  // output stalled: park the word in the skid register
      sv_d = 1'b1;
      sd_d = in_data;
      sl_d = in_last;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ov_q <= 1'b0;
      od_q <= '0;
      ol_q <= 1'b0;
      sv_q <= 1'b0;
      sd_q <= '0;
      sl_q <= 1'b0;
    end else begin
      ov_q <= ov_d;
      od_q <= od_d;
      ol_q <= ol_d;
      sv_q <= sv_d;
      sd_q <= sd_d;
      sl_q <= sl_d;
    end
  end

  logic c_valid, c_ready, c_last;  // the re-cut words
  logic [`ST_OUT_W-1:0] c_data;

  asp_width #(
      .IN_W (`ST_IN_W),
      .OUT_W(`ST_OUT_W)
  ) u_cut (
      .clk,
      .rst_n,
      .in_valid (ov_q),
      .in_ready (cut_ready),
      .in_data  (od_q),
      .in_last  (ol_q),
      .out_valid(c_valid),
      .out_ready(c_ready),
      .out_data (c_data),
      .out_last (c_last)
  );

  // When packing, asp_width takes no input while its packed word waits, so a consumer that
  // needs two cycles per word (a serialiser downstream) would cost it a cycle per word: a
  // 2-word FIFO after it lets it pack the next word meanwhile.
  if (`ST_OUT_W > `ST_IN_W) begin : gen_buffer
    logic [$clog2(OUT_FIFO_DEPTH+1)-1:0] count;
    asp_fifo #(
        .WIDTH(`ST_OUT_W + 1),
        .DEPTH(OUT_FIFO_DEPTH)
    ) u_buf (
        .clk,
        .rst_n,
        .push_valid(c_valid),
        .push_ready(c_ready),
        .push_data ({c_last, c_data}),
        .pop_valid (out_valid),
        .pop_ready (out_ready),
        .pop_data  ({out_last, out_data}),
        .count
    );
    logic unused_count;
    assign unused_count = &{1'b0, count};
  end else begin : gen_direct
    assign out_valid = c_valid;
    assign c_ready   = out_ready;
    assign out_data  = c_data;
    assign out_last  = c_last;
  end

  logic unused;
  assign unused = &{1'b0, cfg_user};

endmodule : st_passthrough
