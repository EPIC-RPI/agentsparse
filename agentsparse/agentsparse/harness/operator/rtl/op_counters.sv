// Module:     op_counters
// Function:   The shell's counters: two memory-path counter sets (the resident port with
//             the output stream, the feeder's port with the input stream) and the
//             resident port's active cycles (op_active).
// Golden:     none (structural)
// Latency:    as mp_counters (1 cycle) and op_active (2 cycles)
// Interfaces: start (clear), run; res_ev, res_beats, res_occ, res_arvalid, res_rvalid
//             (resident port and output stream events); in_ev, in_beats, in_occ (feeder
//             port and input stream events); counters (both sets, model/config.py
//             order), active (res_active_cycles)
// Parameters: BEATS_W, OCC_W, CNT_W, N_COUNTERS, OP_N_COUNTERS, EV_W
`include "mp_params.svh"
`include "op_params.svh"

module op_counters (
    input logic clk,
    input logic rst_n,

    input logic start,
    input logic run,

    // per port: {req_fire, rsp_fire, req_stall, rsp_stall, s_fire, s_stall}
    input logic [   `OP_EV_W-1:0] res_ev,
    input logic [`MP_BEATS_W-1:0] res_beats,
    input logic [  `MP_OCC_W-1:0] res_occ,
    input logic                   res_arvalid,
    input logic                   res_rvalid,
    input logic [   `OP_EV_W-1:0] in_ev,
    input logic [`MP_BEATS_W-1:0] in_beats,
    input logic [  `MP_OCC_W-1:0] in_occ,

    output logic [`MP_CNT_W*`OP_N_COUNTERS-1:0] counters,
    output logic [               `MP_CNT_W-1:0] active
);

  localparam int unsigned HALF = `MP_CNT_W * `MP_N_COUNTERS;  // one counter set's bits
  // Event bits of res_ev / in_ev (the order in the port comment above).
  localparam int unsigned E_REQ = 5, E_RSP = 4, E_REQ_STALL = 3, E_RSP_STALL = 2;
  localparam int unsigned E_S_FIRE = 1, E_S_STALL = 0;

  if (`OP_N_COUNTERS != 2 * `MP_N_COUNTERS) begin : gen_check_counters
    $error("op_counters: the counter map is two memory-path counter sets");
  end

  mp_counters u_res_counters (
      .clk,
      .rst_n,
      .clear    (start),
      .run,
      .req_fire (res_ev[E_REQ]),
      .req_beats(res_beats),
      .rsp_fire (res_ev[E_RSP]),
      .req_stall(res_ev[E_REQ_STALL]),
      .rsp_stall(res_ev[E_RSP_STALL]),
      .out_fire (res_ev[E_S_FIRE]),
      .out_stall(res_ev[E_S_STALL]),
      .occupancy(res_occ),
      .counters (counters[HALF-1:0])
  );

  mp_counters u_in_counters (
      .clk,
      .rst_n,
      .clear    (start),
      .run,
      .req_fire (in_ev[E_REQ]),
      .req_beats(in_beats),
      .rsp_fire (in_ev[E_RSP]),
      .req_stall(in_ev[E_REQ_STALL]),
      .rsp_stall(in_ev[E_RSP_STALL]),
      .out_fire (in_ev[E_S_FIRE]),
      .out_stall(in_ev[E_S_STALL]),
      .occupancy(in_occ),
      .counters (counters[2*HALF-1:HALF])
  );

  op_active u_res_active (
      .clk,
      .rst_n,
      .clear    (start),
      .run,
      .occupancy(res_occ),
      .arvalid  (res_arvalid),
      .rvalid   (res_rvalid),
      .count    (active)
  );

endmodule : op_counters
