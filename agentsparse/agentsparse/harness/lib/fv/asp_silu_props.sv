// Properties: asp_silu (asp prove --library asp_silu; live assertions in every simulation
//             that instantiates it). Ours, Apache-2.0.
// prove:      cover_depth=20
//
// Both streams keep the valid/ready contract (out_y held while stalled); an input is
// accepted within three cycles when the sink withholds ready at most two cycles in a row;
// no result is lost, duplicated or created, at most STAGES (5) are in flight, and at full
// rate a result leaves exactly 5 cycles after its input. The values are not proven here:
// the cell is a function of one 21-bit input, and the bench feeds every one of the 2**21
// inputs under random gaps and stalls (tb/asp_silu, nightly) against model/asp_silu.py.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_silu_props (
    input logic clk,
    input logic rst_n,
    input logic in_valid,
    input logic in_ready,
    input logic out_valid,
    input logic out_ready
);

  localparam int unsigned LAT = 5;  // an input transfer in t -> out_valid in t + LAT

  logic seen_q = 1'b0;  // a reset has passed
  logic [LAT-1:0] fire_q = '0;  // in transfers of the last LAT cycles, newest in bit 0
  logic [LAT-1:0] ready_q = '0;  // out_ready of the last LAT cycles
  logic live;

  assign live = rst_n && seen_q;

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      fire_q  <= '0;
      ready_q <= '0;
    end else begin
      fire_q  <= {fire_q[LAT-2:0], in_valid && in_ready};
      ready_q <= {ready_q[LAT-2:0], out_ready};
    end
  end

  always_comb begin
    if (live) begin
      // the sink was ready in every cycle since the input went in: no stall delayed it
      a_on_time : assert (!(fire_q[LAT-1] && &ready_q[LAT-2:0]) || out_valid);
      c_full_rate : cover (fire_q[LAT-1] && &ready_q && out_valid && out_ready);
    end
  end

endmodule

bind asp_silu asp_stream_in_chk #(.W(21), .WAIT(3)) u_in_chk (.clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_x));
bind asp_silu asp_stream_out_chk #(.W(21), .FAIR(2)) u_out_chk (.clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_y));
bind asp_silu asp_stream_order_chk #(.W(1), .HOLD(5)) u_order_chk (.clk, .rst_n, .in_valid, .in_ready, .in_data(1'b0), .out_valid, .out_ready, .out_data(1'b0));
bind asp_silu asp_silu_props u_props (.*);
/* verilator lint_on PROCASSINIT */
