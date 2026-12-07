// Module:     st_rle
// Function:   Run-length encoder (the stream harness's reference unit): consecutive equal
//             IN_W input words leave as one OUT_W word {count, value}, value in the low
//             IN_W bits; a run at the largest count closes and the next word starts anew.
// Golden:     model/rle.py::run
// Latency:    data dependent: a run leaves 1 cycle after the word that ends it is taken
//             (the frame's last run: 2 cycles after in_last); one input word per cycle
// Interfaces: config [static]: cfg_user (unused);
//             in [stream]: in_valid, in_ready, in_data, in_last (stream in, IN_W);
//             out [stream]: out_valid, out_ready, out_data, out_last (stream out, OUT_W)
// Parameters: IN_W, OUT_W, CFG_W
`include "st_params.svh"

module st_rle (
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

  localparam int unsigned CW = `ST_OUT_W - `ST_IN_W;  // run-count field bits
  localparam logic [CW-1:0] MOST = '1;  // longest run one output word can hold

  if (`ST_OUT_W <= `ST_IN_W) begin : gen_check_widths
    $error("st_rle: OUT_W must exceed IN_W (the count field is OUT_W - IN_W bits)");
  end

  logic have_q, have_d;  // a run is open
  logic [`ST_IN_W-1:0] val_q, val_d;  // its value
  logic [CW-1:0] cnt_q, cnt_d;  // its length so far
  logic fin_q, fin_d;  // the frame has ended: the open run leaves as the last word
  logic ov_q, ov_d, ol_q, ol_d;  // output register: holds a word, it ends the frame
  logic [`ST_OUT_W-1:0] od_q, od_d;
  logic out_free, in_fire, closes;

  assign out_free = !ov_q || out_ready;  // the output register is empty or leaving
  assign in_ready = !fin_q && out_free;  // a taken word may close a run: needs the register
  assign in_fire  = in_valid && in_ready;
  assign closes   = have_q && (in_data != val_q || cnt_q == MOST);

  always_comb begin
    have_d = have_q;
    val_d  = val_q;
    cnt_d  = cnt_q;
    fin_d  = fin_q;
    ov_d   = ov_q && !out_ready;
    od_d   = od_q;
    ol_d   = ol_q;
    if (in_fire) begin
      if (closes) begin  // the open run leaves; this word opens the next
        ov_d = 1'b1;
        od_d = {cnt_q, val_q};
        ol_d = 1'b0;
      end
      if (closes || !have_q) begin
        val_d = in_data;
        cnt_d = CW'(1);
      end else begin
        cnt_d = cnt_q + CW'(1);
      end
      have_d = 1'b1;
      fin_d  = in_last;
    end else if (fin_q && out_free) begin  // the frame's last run leaves
      ov_d   = 1'b1;
      od_d   = {cnt_q, val_q};
      ol_d   = 1'b1;
      have_d = 1'b0;
      fin_d  = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      have_q <= 1'b0;
      val_q  <= '0;
      cnt_q  <= '0;
      fin_q  <= 1'b0;
      ov_q   <= 1'b0;
      od_q   <= '0;
      ol_q   <= 1'b0;
    end else begin
      have_q <= have_d;
      val_q  <= val_d;
      cnt_q  <= cnt_d;
      fin_q  <= fin_d;
      ov_q   <= ov_d;
      od_q   <= od_d;
      ol_q   <= ol_d;
    end
  end

  assign out_valid = ov_q;
  assign out_data  = od_q;
  assign out_last  = ol_q;

  logic unused;
  assign unused = &{1'b0, cfg_user};

endmodule : st_rle
