// Module:     mc_counters
// Function:   The harness's counters inside the controller: how each request found its
//             row (hit, miss, conflict, by its first command), commands by type, queue
//             occupancy (sum and maximum), refresh blocking, user-port stalls, and the
//             pipeline's own events (picks found illegal at issue, row picks that yielded).
// Golden:     model/counters.py::counters_trace
// Latency:    1 cycle (an event in cycle t is counted from cycle t+1)
// Interfaces: clear (pulse); cmd_ev (mc_cmd's events, bits EV_*), col_first, row_first
//             (the issued command is its request's first), occ (levels); req_valid/
//             req_ready and rsp_valid/rsp_ready (user-port handshakes, observed) -> cnt
//             (N_CNT counters of CNT_W bits, in model/config.py COUNTERS order)
// Parameters: N_CNT, CNT_W, QA_W, EV_N, EV_ACT, EV_PRE, EV_PREA, EV_REF, EV_RD, EV_ROW,
//             EV_BUSY, EV_DROP, EV_YIELD
`include "mc_params.svh"

module mc_counters (
    input logic clk,
    input logic rst_n,
    input logic clear,

    input logic [`MC_EV_N-1:0] cmd_ev,
    input logic                col_first,
    input logic                row_first,
    input logic [  `MC_QA_W:0] occ,
    input logic                req_valid,
    input logic                req_ready,
    input logic                rsp_valid,
    input logic                rsp_ready,

    output logic [`MC_N_CNT-1:0][`MC_CNT_W-1:0] cnt
);

  localparam int unsigned OCC_SUM = 8;  // index of occ_sum (model/config.py COUNTERS)
  localparam int unsigned OCC_MAX = 9;  // index of occ_max

  logic [`MC_N_CNT-1:0][`MC_CNT_W-1:0] cnt_q, cnt_d;
  logic [`MC_N_CNT-1:0] ev;  // one-cycle events, in counter order (occ slots unused)
  logic act, pre, rd;

  assign act = cmd_ev[`MC_EV_ACT];
  assign pre = cmd_ev[`MC_EV_PRE];
  assign rd = cmd_ev[`MC_EV_RD];

  // Bit k counts into counter k: row hits, misses, conflicts, ACT, PRE, PREA, REF, RD,
  // (occ_sum, occ_max), refresh busy, request stalls, response stalls, response beats,
  // picks dropped at issue, row picks yielded.
  assign ev = {
    cmd_ev[`MC_EV_YIELD],
    cmd_ev[`MC_EV_DROP],
    rsp_valid && rsp_ready,
    rsp_valid && !rsp_ready,
    req_valid && !req_ready,
    cmd_ev[`MC_EV_BUSY],
    1'b0,
    1'b0,
    rd,
    cmd_ev[`MC_EV_REF],
    cmd_ev[`MC_EV_PREA],
    pre,
    act,
    pre && row_first,
    act && row_first,
    rd && col_first
  };

  always_comb begin
    for (int k = 0; k < `MC_N_CNT; k++) cnt_d[k] = cnt_q[k] + `MC_CNT_W'(ev[k]);
    cnt_d[OCC_SUM] = cnt_q[OCC_SUM] + `MC_CNT_W'(occ);
    cnt_d[OCC_MAX] = (`MC_CNT_W'(occ) > cnt_q[OCC_MAX]) ? `MC_CNT_W'(occ) : cnt_q[OCC_MAX];
    if (clear) cnt_d = '0;
  end

  assign cnt = cnt_q;

  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else cnt_q <= cnt_d;
  end

  // The row-pick event is counted as its ACT or PRE.
  logic unused;
  assign unused = &{1'b0, cmd_ev[`MC_EV_ROW]};

endmodule : mc_counters
