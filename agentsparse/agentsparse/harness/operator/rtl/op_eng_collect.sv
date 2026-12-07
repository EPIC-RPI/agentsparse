// Module:     op_eng_collect
// Function:   The in-order return of an engine array: each engine's output frames pass a
//             spill register of their own, and the array's output takes engine f mod
//             N_ENG's next frame as its frame f (the rotation restarts at every start), so
//             frames leave in the order they came in. Each engine returns one output
//             frame per input frame (the slot rule). It also answers the array's done:
//             every engine has pulsed done since start and no spill register holds a beat.
// Golden:     model/engines.py::collect
// Latency:    engine beat -> output beat 1 cycle (spill register); the last engine's done
//             -> done 1 cycle, or 1 cycle after the last held beat left
// Interfaces: start [pulse]: start (the rotation restarts, done flags clear);
//             e_done [pulse]: e_done (engine k at bit k);
//             done [pulse]: done (once per call);
//             e [stream]: e_valid, e_ready, e_data, e_last (engine k at bit/slice k);
//             out [stream]: out_valid, out_ready, out_data, out_last;
//             cell reset [level]: rst_ni (registered, active low)
// Parameters: N_ENG (engines, a power of two 1..32), OUT_W
`include "mp_params.svh"

module op_eng_collect #(
    parameter int unsigned N_ENG = 2  // engines (1, 2, 4, 8, 16 or 32)
) (
    input logic clk,
    input logic rst_n,
    input logic rst_ni,

    input  logic             start,
    input  logic [N_ENG-1:0] e_done,
    output logic             done,

    input  logic [      N_ENG-1:0] e_valid,
    output logic [      N_ENG-1:0] e_ready,
    input  logic [N_ENG*`MP_OUT_W-1:0] e_data,
    input  logic [      N_ENG-1:0] e_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  localparam int unsigned LOG2 = $clog2(N_ENG);
  localparam int unsigned PTR_W = (LOG2 > 0) ? LOG2 : 1;

  typedef struct packed {
    logic                 last;
    logic [`MP_OUT_W-1:0] data;
  } beat_t;

  logic [PTR_W-1:0] ptr_q, ptr_d;
  logic [N_ENG-1:0] seen_q, seen_d, s_valid, s_ready;
  logic given_q, given_d, done_d, done_q;
  beat_t [N_ENG-1:0] e_beat, s_beat;
  beat_t pick;

  for (genvar k = 0; k < N_ENG; k++) begin : gen_eng
    assign e_beat[k] = '{last: e_last[k], data: e_data[`MP_OUT_W*k+:`MP_OUT_W]};
    spill_register #(
        .T(beat_t)
    ) u_spill (
        .clk_i  (clk),
        .rst_ni (rst_ni),
        .valid_i(e_valid[k]),
        .ready_o(e_ready[k]),
        .data_i (e_beat[k]),
        .valid_o(s_valid[k]),
        .ready_i(s_ready[k]),
        .data_o (s_beat[k])
    );
  end

  // AND-OR multiplexer on the rotation pointer (registered): no valid depends on a ready
  always_comb begin
    pick = '0;
    for (int unsigned k = 0; k < N_ENG; k++) begin
      if (int'(ptr_q) == k) pick = s_beat[k];
      s_ready[k] = out_ready && (int'(ptr_q) == k);
    end
  end
  assign out_valid = s_valid[ptr_q];
  assign out_data  = pick.data;
  assign out_last  = pick.last;

  always_comb begin
    ptr_d = ptr_q;
    if (out_valid && out_ready && out_last) ptr_d = (LOG2 > 0) ? PTR_W'(ptr_q + 1'b1) : '0;
    seen_d  = seen_q | e_done;
    given_d = given_q;
    done_d  = 1'b0;
    if (start) begin
      ptr_d   = '0;
      seen_d  = '0;
      given_d = 1'b0;
    end else if (!given_q && (&seen_q) && !(|s_valid)) begin
      done_d  = 1'b1;
      given_d = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ptr_q   <= '0;
      seen_q  <= '0;
      given_q <= 1'b1;  // no call yet: nothing to answer
      done_q  <= 1'b0;
    end else begin
      ptr_q   <= ptr_d;
      seen_q  <= seen_d;
      given_q <= given_d;
      done_q  <= done_d;
    end
  end

  assign done = done_q;

endmodule : op_eng_collect
