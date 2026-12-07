// Module:     st_counters
// Function:   The stream wrapper's job state and counters (order as model/config.py
//             COUNTERS): start clears and begins a job, the out_last handshake ends it;
//             busy cycles, input and output beats and stalls, first-in to first-out latency.
// Golden:     model/counters.py::trace
// Latency:    1 cycle (an event in cycle t is visible in the counters from cycle t+1;
//             done pulses the cycle after the out_last handshake)
// Interfaces: start [pulse]: start (clear and run);
//             events [pulse]: in_fire, in_stall, out_fire, out_stall, out_last (this cycle's
//               stream events);
//             run [level]: run (job in progress);
//             done [pulse]: done;
//             counters [level]: counters (counter k at [CNT_W*k +: CNT_W])
// Parameters: CNT_W, N_COUNTERS
`include "st_params.svh"

module st_counters (
    input logic clk,
    input logic rst_n,

    input logic start,
    input logic in_fire,
    input logic in_stall,
    input logic out_fire,
    input logic out_stall,
    input logic out_last,

    output logic                                run,
    output logic                                done,
    output logic [`ST_CNT_W*`ST_N_COUNTERS-1:0] counters
);

  localparam int unsigned N = `ST_N_COUNTERS;  // number of counters
  // Counter indices, in the order of model/config.py COUNTERS.
  localparam int unsigned BUSY = 0, IN_BEATS = 1, OUT_BEATS = 2, IN_STALL = 3;
  localparam int unsigned OUT_STALL = 4, LATENCY = 5;
  localparam int unsigned N_LISTED = 6;  // counters named above

  if (N != N_LISTED) begin : gen_check_n
    $error("st_counters: the index list above must name every counter");
  end

  logic run_q, run_d, done_q, done_d;
  logic seen_in_q, seen_in_d;  // an input word has been taken in this job
  logic seen_out_q, seen_out_d;  // an output word has left in this job
  logic [N-1:0][`ST_CNT_W-1:0] cnt_q, cnt_d;  // packed: one reset value
  logic [N-1:0][`ST_CNT_W-1:0] inc;  // what each counter adds this cycle

  always_comb begin
    inc[BUSY]      = `ST_CNT_W'(1);
    inc[IN_BEATS]  = `ST_CNT_W'(in_fire);
    inc[OUT_BEATS] = `ST_CNT_W'(out_fire);
    inc[IN_STALL]  = `ST_CNT_W'(in_stall);
    inc[OUT_STALL] = `ST_CNT_W'(out_stall);
    inc[LATENCY]   = `ST_CNT_W'(seen_in_q && !seen_out_q);
  end

  always_comb begin
    run_d      = run_q;
    done_d     = 1'b0;
    seen_in_d  = seen_in_q;
    seen_out_d = seen_out_q;
    cnt_d      = cnt_q;
    if (start) begin
      run_d      = 1'b1;
      seen_in_d  = 1'b0;
      seen_out_d = 1'b0;
      cnt_d      = '0;
    end else if (run_q) begin
      for (int unsigned k = 0; k < N; k++) cnt_d[k] = cnt_q[k] + inc[k];
      seen_in_d  = seen_in_q || in_fire;
      seen_out_d = seen_out_q || out_fire;
      if (out_fire && out_last) begin
        run_d  = 1'b0;
        done_d = 1'b1;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      run_q      <= 1'b0;
      done_q     <= 1'b0;
      seen_in_q  <= 1'b0;
      seen_out_q <= 1'b0;
      cnt_q      <= '0;
    end else begin
      run_q      <= run_d;
      done_q     <= done_d;
      seen_in_q  <= seen_in_d;
      seen_out_q <= seen_out_d;
      cnt_q      <= cnt_d;
    end
  end

  assign run  = run_q;
  assign done = done_q;

  always_comb begin
    for (int unsigned k = 0; k < N; k++) counters[`ST_CNT_W*k+:`ST_CNT_W] = cnt_q[k];
  end

endmodule : st_counters
