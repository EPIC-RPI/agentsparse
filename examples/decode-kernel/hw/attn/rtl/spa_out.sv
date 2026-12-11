// Module:     spa_out
// Function:   Packs the frame's sums into output beats (out_words): each accumulator row of
//             VLANES int64 words leaves as VLANES / 4 beats, channel order; after a query's
//             last row one beat holds den in its low word and three zero words. out_last
//             marks the frame's last beat; done pulses with its handshake.
// Golden:     model/op_spa.py::out_beats
// Latency:    1 cycle from a row to its first beat; one beat per cycle while out_ready;
//             out_data and out_last straight from registers (the shell's port timing)
// Interfaces: r [stream]: r_valid, r_ready, r_row, r_den, r_qlast, r_last;
//             out [stream]: out_valid, out_ready, out_data, out_last;
//             frame [pulse]: done
// Parameters: VLANES, ACC_W, OUT_W
`include "mp_params.svh"
`include "params.svh"

module spa_out #(
    parameter int unsigned VL = `VLANES,  // words per row
    parameter int unsigned ACC_W = `ACC_W  // bits of a word
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 r_valid,
    output logic                 r_ready,
    input  logic [ VL*ACC_W-1:0] r_row,
    input  logic [    ACC_W-1:0] r_den,
    input  logic                 r_qlast,
    input  logic                 r_last,
    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,
    output logic                 done
);

  localparam int unsigned BPR = VL * ACC_W / `MP_OUT_W;  // beats per row
  localparam int unsigned B_W = $clog2(BPR + 1);  // bits of a beat count

  logic v_q, v_d, ql_q, ql_d, l_q, l_d, den_beat, last_q, last_d;
  logic [`MP_OUT_W-1:0] data_q, data_d;  // the beat on the port (row_q's beat b_q, or den)
  logic [VL*ACC_W-1:0] row_q, row_d;
  logic [ACC_W-1:0] den_q, den_d;
  logic [B_W-1:0] b_q, b_d;  // beat of the row (BPR: the den beat)
  logic move;

  assign den_beat = (b_q == B_W'(BPR));
  assign move = out_valid && out_ready;
  assign r_ready = !v_q;

  always_comb begin
    {v_d, ql_d, l_d, row_d, den_d, b_d} = {v_q, ql_q, l_q, row_q, den_q, b_q};
    {data_d, last_d} = {data_q, last_q};
    if (r_valid && r_ready) begin
      {v_d, ql_d, l_d, row_d, den_d, b_d} = {1'b1, r_qlast, r_last, r_row, r_den, B_W'(0)};
      {data_d, last_d} = {r_row[0+:`MP_OUT_W], 1'b0};
    end else if (move) begin
      if (den_beat || (b_q == B_W'(BPR - 1) && !ql_q)) v_d = 1'b0;
      else b_d = b_q + B_W'(1);
      // the next beat, registered: row_q's beat b_q + 1, or den after the last
      data_d = `MP_OUT_W'(den_q);
      for (int unsigned b = 0; b + 1 < BPR; b++) begin
        if (b_q == B_W'(b)) data_d = row_q[(b+1)*`MP_OUT_W+:`MP_OUT_W];
      end
      last_d = (b_q == B_W'(BPR - 1)) && l_q;  // the den beat of the frame's last query
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v_q <= 1'b0;
      ql_q <= 1'b0;
      l_q <= 1'b0;
      row_q <= '0;
      den_q <= '0;
      b_q <= '0;
      data_q <= '0;
      last_q <= 1'b0;
    end else begin
      v_q <= v_d;
      ql_q <= ql_d;
      l_q <= l_d;
      row_q <= row_d;
      den_q <= den_d;
      b_q <= b_d;
      data_q <= data_d;
      last_q <= last_d;
    end
  end

  assign out_valid = v_q;
  assign out_data = data_q;
  assign out_last = last_q;  // den_beat && l_q, registered
  assign done = move && out_last;

endmodule : spa_out
