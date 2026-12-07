// Module:     topk_matvec
// Function:   Top-k column-select matvec: the selector (topk_select, or dense_select for
//             the DENSE baseline) emits the kept (index, value) pairs; each one reads its
//             weight column, and the MAC lanes accumulate y = W[:, sel] @ x[sel].
// Golden:     model/topk_matvec.py::topk_matvec
// Latency:    selector latency + 3 cycles from start to done (vector_cycles in the model)
// Interfaces: start (pulse, accepted when busy is low), busy, done (pulse);
//             activation read port act_rd_en / act_rd_addr -> act_rd_data one cycle later;
//             column read port col_req / col_addr -> col_data one cycle later;
//             out_acc held from done to the next start; cols_read counter since reset
// Parameters: DENSE, N_OUT, ACT_W, W_W, ACC_W, IDX_W, COUNT_W

`include "params.svh"

module topk_matvec (
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            start,
    output logic                            busy,
    output logic                            done,
    output logic                            act_rd_en,
    output logic        [       `IDX_W-1:0] act_rd_addr,
    input  logic signed [       `ACT_W-1:0] act_rd_data,
    output logic                            col_req,
    output logic        [       `IDX_W-1:0] col_addr,
    input  logic        [  `N_OUT*`W_W-1:0] col_data,
    output logic        [`N_OUT*`ACC_W-1:0] out_acc,
    output logic        [     `COUNT_W-1:0] cols_read
);

  logic go;  // start accepted
  logic sel_busy, sel_done, sel_en;
  logic [`IDX_W-1:0] sel_idx;
  logic signed [`ACT_W-1:0] sel_x;
  logic busy_d, busy_q;
  logic col_valid_d, col_valid_q;  // col_data holds the column of x_q
  logic signed [`ACT_W-1:0] x_d, x_q;  // activation waiting for its column
  logic [2:0] tail_d, tail_q;  // sel_done delayed through column read, product, add
  logic [`COUNT_W-1:0] cols_d, cols_q;

  if (`DENSE) begin : g_dense
    dense_select u_select (
        .clk(clk),
        .rst_n(rst_n),
        .start(go),
        .busy(sel_busy),
        .done(sel_done),
        .act_rd_en(act_rd_en),
        .act_rd_addr(act_rd_addr),
        .act_rd_data(act_rd_data),
        .sel_en(sel_en),
        .sel_idx(sel_idx),
        .sel_x(sel_x)
    );
  end else begin : g_topk
    topk_select u_select (
        .clk(clk),
        .rst_n(rst_n),
        .start(go),
        .busy(sel_busy),
        .done(sel_done),
        .act_rd_en(act_rd_en),
        .act_rd_addr(act_rd_addr),
        .act_rd_data(act_rd_data),
        .sel_en(sel_en),
        .sel_idx(sel_idx),
        .sel_x(sel_x)
    );
  end

  mac_lanes u_mac (
      .clk     (clk),
      .rst_n   (rst_n),
      .clear   (go),
      .in_valid(col_valid_q),
      .in_x    (x_q),
      .in_col  (col_data),
      .acc     (out_acc)
  );

  always_comb begin
    go          = start && !busy_q && !sel_busy;
    col_valid_d = sel_en;
    x_d         = sel_x;
    tail_d      = {tail_q[1:0], sel_done};
    cols_d      = cols_q + `COUNT_W'(sel_en);
    busy_d      = busy_q;
    if (go) busy_d = 1'b1;
    else if (tail_q[2]) busy_d = 1'b0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy_q      <= 1'b0;
      col_valid_q <= 1'b0;
      x_q         <= '0;
      tail_q      <= '0;
      cols_q      <= '0;
    end else begin
      busy_q      <= busy_d;
      col_valid_q <= col_valid_d;
      x_q         <= x_d;
      tail_q      <= tail_d;
      cols_q      <= cols_d;
    end
  end

  assign busy      = busy_q;
  assign done      = tail_q[2];
  assign col_req   = sel_en;
  assign col_addr  = sel_idx;
  assign cols_read = cols_q;

endmodule
