// Module:     spa_smax_ybuf
// Function:   The key side of the softmax: the logit buffer, one half per open entry, the
//             entry's running maximum, and the queue of the entries' reference candidates
//             mb = ceil(max / 256), pushed at each entry's last logit.
// Golden:     model/op_spa.py::entry_ref
// Latency:    an entry's mb is offered two cycles after its last logit is taken (pushed from
//             the registered maximum the cycle after); a buffer read returns its word one
//             cycle after the address (registered)
// Interfaces: ctrl [pulse]: start;
//             y [stream]: y_valid, y_ready, y_y, y_tok, y_ok, y_last;
//             ref [stream]: ref_valid, ref_ready, ref_mb;
//             free [pulse]: free;
//             rd [memory]: rd_par, rd_addr, rd_data
// Parameters: G_MAX, Y_W, FY, T
`include "params.svh"

module spa_smax_ybuf #(
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned Y_W = `Y_W,  // bits of a logit
    parameter int unsigned FY = `FY,  // fractional bits of a logit
    parameter int unsigned TOK_W = $clog2(`T),  // bits of a token index
    parameter int unsigned REF_W = Y_W - FY + 1  // bits of a reference candidate
) (
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic y_valid,
    output logic y_ready,
    input logic [G_MAX*Y_W-1:0] y_y,
    input logic [TOK_W-1:0] y_tok,
    input logic y_ok,
    input logic y_last,
    output logic ref_valid,
    input logic ref_ready,
    output logic [G_MAX*REF_W-1:0] ref_mb,
    input logic free,
    output logic rd_par,
    input logic [TOK_W:0] rd_addr,
    output logic [G_MAX*Y_W-1:0] rd_data
);

  localparam int unsigned CEIL = (1 << FY) - 1;  // ceil(x / 256) = floor((x + 255) / 256)
  localparam int unsigned MAX_OPEN = 2;  // entries open at once (the buffer's two halves)

  logic key_par_q, key_par_d;  // the half the key side writes
  logic val_par_q, val_par_d;  // the half the value side reads
  logic [1:0] open_q, open_d;  // entries begun by the key side and not yet freed
  logic [G_MAX*Y_W-1:0] kmax_q, kmax_d;  // the entry's maximum so far, per query
  logic [G_MAX*REF_W-1:0] mb;  // ceil(kmax_q / 256): the candidate of the entry just ended
  logic pend_q, pend_d;  // an entry's last logit was taken last cycle: its mb is pushed now
  logic y_take, push_ready, room;
  logic [1:0] ref_count;

  // the key side may not begin a third entry; its last token waits for room in the queue,
  // counting the candidate still to be pushed
  assign room    = (ref_count + 2'(pend_q)) < 2'(MAX_OPEN);
  assign y_ready = (y_tok != '0 || open_q != 2'(MAX_OPEN)) && (!y_last || room);
  assign y_take  = y_valid && y_ready;
  assign pend_d  = y_take && y_last;
  assign rd_par  = val_par_q;

  // the entry's maximum: its first token starts it, a later valid token can raise it
  for (genvar g = 0; g < G_MAX; g++) begin : gen_max
    logic signed [Y_W-1:0] y, kmax, ymax;
    assign y = y_y[g*Y_W+:Y_W];
    assign kmax = kmax_q[g*Y_W+:Y_W];
    assign ymax = (y_tok == '0 || (y_ok && y > kmax)) ? y : kmax;
    assign kmax_d[g*Y_W+:Y_W] = y_take ? ymax : kmax;
    // from the register: kmax_q holds the ended entry's maximum in the cycle pend_q is high
    assign mb[g*REF_W+:REF_W] = REF_W'((kmax + $signed(Y_W'(CEIL))) >>> FY);
  end

  // the halves: the key side moves on at an entry's last logit, the value side when it
  // frees the entry it read; a frame starts with both on half 0 and nothing open
  always_comb begin
    key_par_d = key_par_q ^ (y_take && y_last);
    val_par_d = val_par_q ^ free;
    open_d = open_q + 2'(y_take && y_tok == '0) - 2'(free);
    if (start) {key_par_d, val_par_d, open_d} = '0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      key_par_q <= 1'b0;
      val_par_q <= 1'b0;
      open_q    <= '0;
      kmax_q    <= '0;
      pend_q    <= 1'b0;
    end else begin
      key_par_q <= key_par_d;
      val_par_q <= val_par_d;
      open_q    <= open_d;
      kmax_q    <= kmax_d;
      pend_q    <= pend_d;
    end
  end

  asp_ram_sdp #(
      .AW(TOK_W + 1),
      .DW(G_MAX * Y_W)
  ) u_buf (  // word {half, token}: the logits of every query
      .clk,
      .wr_en  (y_take),
      .wr_addr({key_par_q, y_tok}),
      .wr_data(y_y),
      .rd_addr,
      .rd_data
  );

  asp_fifo #(
      .WIDTH(G_MAX * REF_W),
      .DEPTH(MAX_OPEN)
  ) u_refs (  // the entries' mb, from the key side's last token to the value side's first
      .clk,
      .rst_n,
      .push_valid(pend_q),
      .push_ready,
      .push_data (mb),
      .pop_valid (ref_valid),
      .pop_ready (ref_ready),
      .pop_data  (ref_mb),
      .count     (ref_count)
  );

  logic unused;
  assign unused = &{1'b0, push_ready};  // room implies it (pend_q only after room)

endmodule : spa_smax_ybuf
