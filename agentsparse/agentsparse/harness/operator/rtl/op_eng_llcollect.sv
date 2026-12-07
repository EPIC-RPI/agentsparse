// Module:     op_eng_llcollect
// Function:   The in-order return of a least-loaded engine array: each engine's output
//             frames pass a FIFO of their own (asp_fifo, OBUF beats: an engine that has
//             written a whole output frame there is done and takes another frame while an
//             older frame of another engine still leaves), and the array's next output frame
//             is the next one of the engine at the head of the order queue (the engine
//             op_eng_lldispatch gave that frame); the head is popped at the frame's last
//             beat. Each engine returns one output frame per input frame (the slot rule).
//             It also answers the array's done: the dispatcher idle (every frame handed
//             out, every engine done), the order queue empty and every FIFO empty.
// Golden:     model/engines.py::collect_ordered
// Latency:    engine beat -> output beat 1 cycle (asp_fifo); the last frame's last
//             beat -> done 1 cycle after the dispatcher reports idle
// Interfaces: start [pulse]: start (done clears);
//             idle [level]: idle (the dispatcher's);
//             done [pulse]: done (once per call);
//             ord [stream]: ord_valid, ord_ready, ord_id (engine of the next frame);
//             e [stream]: e_valid, e_ready, e_data, e_last (engine k at bit/slice k);
//             out [stream]: out_valid, out_ready, out_data, out_last;
//             cell reset [level]: rst_ni (registered, active low)
// Parameters: N_ENG (engines, a power of two 1..16), OBUF (beats buffered per engine, a
//             power of two: one output frame at least, or engines finish in input order),
//             OUT_W
`include "mp_params.svh"

module op_eng_llcollect #(
    parameter int unsigned N_ENG = 2,  // engines (1, 2, 4, 8 or 16)
    parameter int unsigned OBUF  = 256  // output beats buffered per engine
) (
    input logic clk,
    input logic rst_n,
    input logic rst_ni,

    input  logic start,
    input  logic idle,
    output logic done,

    input  logic                                         ord_valid,
    output logic                                         ord_ready,
    input  logic [((N_ENG > 1) ? $clog2(N_ENG) : 1)-1:0] ord_id,

    input  logic [          N_ENG-1:0] e_valid,
    output logic [          N_ENG-1:0] e_ready,
    input  logic [N_ENG*`MP_OUT_W-1:0] e_data,
    input  logic [          N_ENG-1:0] e_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  typedef struct packed {
    logic                 last;
    logic [`MP_OUT_W-1:0] data;
  } beat_t;

  logic [N_ENG-1:0] s_valid, s_ready;
  logic given_q, given_d, done_q, done_d;
  beat_t [N_ENG-1:0] e_beat, s_beat;
  beat_t pick;

  logic [N_ENG-1:0][$clog2(OBUF+1)-1:0] obuf_count;  // not read: the FIFOs' occupancy

  for (genvar k = 0; k < N_ENG; k++) begin : gen_eng
    assign e_beat[k] = '{last: e_last[k], data: e_data[`MP_OUT_W*k+:`MP_OUT_W]};
    asp_fifo #(
        .WIDTH($bits(beat_t)),
        .DEPTH(OBUF)
    ) u_obuf (
        .clk,
        .rst_n,
        .push_valid(e_valid[k]),
        .push_ready(e_ready[k]),
        .push_data (e_beat[k]),
        .pop_valid (s_valid[k]),
        .pop_ready (s_ready[k]),
        .pop_data  (s_beat[k]),
        .count     (obuf_count[k])
    );
  end

  logic unused;
  assign unused = &{1'b0, rst_ni, obuf_count};

  // AND-OR multiplexer on the order queue's head (a register of the queue): no valid
  // depends on a ready
  always_comb begin
    pick = '0;
    for (int unsigned k = 0; k < N_ENG; k++) begin
      if (ord_valid && int'(ord_id) == k) pick = s_beat[k];
      s_ready[k] = out_ready && ord_valid && (int'(ord_id) == k);
    end
  end
  assign out_valid = ord_valid && s_valid[ord_id];
  assign out_data  = pick.data;
  assign out_last  = pick.last;
  assign ord_ready = out_valid && out_ready && out_last;

  always_comb begin
    given_d = given_q;
    done_d  = 1'b0;
    if (start) begin
      given_d = 1'b0;
    end else if (!given_q && idle && !ord_valid && !(|s_valid)) begin
      done_d  = 1'b1;
      given_d = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      given_q <= 1'b1;  // no call yet: nothing to answer
      done_q  <= 1'b0;
    end else begin
      given_q <= given_d;
      done_q  <= done_d;
    end
  end

  assign done = done_q;

endmodule : op_eng_llcollect
