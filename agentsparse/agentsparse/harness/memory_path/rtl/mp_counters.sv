// Module:     mp_counters
// Function:   The wrapper's run-scoped counters (order as model/config.py COUNTERS):
//             busy cycles, requests, beats requested, beats delivered, request stalls,
//             response stalls, output beats, output stalls, occupancy sum and maximum.
// Golden:     model/counters.py::count
// Golden-timing: model/counters.py::visible
// Latency:    2 cycles (an event in cycle t is visible in the counters from cycle t+2:
//             the inputs are registered, then added)
// Interfaces: clear [pulse]: clear (at job start: zero everything);
//             run [level]: run (count only while high);
//             events [pulse]: req_fire, rsp_fire, req_stall, rsp_stall, out_fire, out_stall
//               (this cycle's events);
//             event sizes [level]: req_beats, occupancy;
//             counters [level]: counters (counter k at [CNT_W*k +: CNT_W])
// Parameters: BEATS_W, OCC_W, N_COUNTERS, CNT_W
`include "mp_params.svh"

module mp_counters (
    input logic clk,
    input logic rst_n,

    input logic                   clear,
    input logic                   run,
    input logic                   req_fire,
    input logic [`MP_BEATS_W-1:0] req_beats,
    input logic                   rsp_fire,
    input logic                   req_stall,
    input logic                   rsp_stall,
    input logic                   out_fire,
    input logic                   out_stall,
    input logic [  `MP_OCC_W-1:0] occupancy,

    output logic [`MP_CNT_W*`MP_N_COUNTERS-1:0] counters
);

  localparam int unsigned N = `MP_N_COUNTERS;  // number of counters
  // Counter indices, in the order of model/config.py COUNTERS.
  localparam int unsigned BUSY = 0, REQS = 1, BEATS_REQ = 2, BEATS_DEL = 3, REQ_STALL = 4;
  localparam int unsigned RSP_STALL = 5, OUT_BEATS = 6, OUT_STALL = 7, OCC_SUM = 8;
  localparam int unsigned OCC_MAX = 9;  // the only counter that is not a sum
  localparam int unsigned N_LISTED = 10;  // counters named above

  if (N != N_LISTED) begin : gen_check_n
    $error("mp_counters: the index list above must name every counter");
  end

  // Every input is registered once, so each 64-bit add starts at a register: the
  // counters run one cycle behind the events, clear and run included, and so end with
  // the same values (the last event of a job is added the cycle after run falls).
  logic clear_q, run_q, req_fire_q, rsp_fire_q, req_stall_q, rsp_stall_q;
  logic clear_d, run_d, req_fire_d, rsp_fire_d, req_stall_d, rsp_stall_d;
  logic out_fire_q, out_stall_q, out_fire_d, out_stall_d;
  logic [`MP_BEATS_W-1:0] req_beats_q, req_beats_d;
  logic [`MP_OCC_W-1:0] occ_q, occ_d;
  logic [N-1:0][`MP_CNT_W-1:0] cnt_q, cnt_d;  // packed: one reset value
  logic [N-1:0][`MP_CNT_W-1:0] inc;  // what each sum counter adds this cycle
  logic [`MP_CNT_W-1:0] occ;
  logic [`MP_CNT_W-1:0] keep;  // all ones, zero on clear: masks the held value
  logic count;  // this cycle's events are added

  assign clear_d = clear;
  assign run_d = run;
  assign req_fire_d = req_fire;
  assign req_beats_d = req_beats;
  assign rsp_fire_d = rsp_fire;
  assign req_stall_d = req_stall;
  assign rsp_stall_d = rsp_stall;
  assign out_fire_d = out_fire;
  assign out_stall_d = out_stall;
  assign occ_d = occupancy;
  assign occ = `MP_CNT_W'(occ_q);
  assign keep = {`MP_CNT_W{!clear_q}};
  assign count = run_q && !clear_q;

  always_comb begin
    inc[BUSY] = `MP_CNT_W'(1);
    inc[REQS] = `MP_CNT_W'(req_fire_q);
    inc[BEATS_REQ] = req_fire_q ? `MP_CNT_W'(req_beats_q) : '0;
    inc[BEATS_DEL] = `MP_CNT_W'(rsp_fire_q);
    inc[REQ_STALL] = `MP_CNT_W'(req_stall_q);
    inc[RSP_STALL] = `MP_CNT_W'(rsp_stall_q);
    inc[OUT_BEATS] = `MP_CNT_W'(out_fire_q);
    inc[OUT_STALL] = `MP_CNT_W'(out_stall_q);
    inc[OCC_SUM] = occ;
    inc[OCC_MAX] = '0;
    // clear and run act on the adder's operands, not on the flip-flops' reset and
    // enable pins: next = (held value, zero on clear) + (increment, zero unless counting).
    // The same values as "clear ? 0 : run ? cnt + inc : cnt", but the clear is one LUT
    // input per bit instead of a 1,280-load synchronous-reset net (on the card that net
    // went through a global buffer and was the kernel's slowest path).
    for (int unsigned k = 0; k < N; k++) begin
      if (k == OCC_MAX) cnt_d[k] = (count && occ > cnt_q[k]) ? occ : (cnt_q[k] & keep);
      else cnt_d[k] = (cnt_q[k] & keep) + (inc[k] & {`MP_CNT_W{count}});
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      clear_q <= 1'b0;
      run_q <= 1'b0;
      req_fire_q <= 1'b0;
      req_beats_q <= '0;
      rsp_fire_q <= 1'b0;
      req_stall_q <= 1'b0;
      rsp_stall_q <= 1'b0;
      out_fire_q <= 1'b0;
      out_stall_q <= 1'b0;
      occ_q <= '0;
      cnt_q <= '0;
    end else begin
      clear_q <= clear_d;
      run_q <= run_d;
      req_fire_q <= req_fire_d;
      req_beats_q <= req_beats_d;
      rsp_fire_q <= rsp_fire_d;
      req_stall_q <= req_stall_d;
      rsp_stall_q <= rsp_stall_d;
      out_fire_q <= out_fire_d;
      out_stall_q <= out_stall_d;
      occ_q <= occ_d;
      cnt_q <= cnt_d;
    end
  end

  always_comb begin
    for (int unsigned k = 0; k < N; k++) counters[`MP_CNT_W*k+:`MP_CNT_W] = cnt_q[k];
  end

endmodule : mp_counters
