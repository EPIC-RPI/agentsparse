// Module:     mc_policy
// Function:   The facts the scheduler's two starvation guards need, registered: for each
//             bank, whether some waiting entry hits its open row; which entry is the
//             oldest waiting one, its bank, and whether it waits for that bank to close
//             (another row open).
// Golden:     model/policy.py::policy
// Latency:    1 cycle (the outputs in cycle t+1 describe the queue in cycle t)
// Interfaces: wait_vec, hit_vec, e_bank, head, after (queue), bank_open (bank state); no
//             handshake -> hit_waiting, old_valid, old_idx, old_bank, old_conflict
// Parameters: QUEUE_DEPTH, QA_W, NB, BANK_W
//
// Registering these takes the queue-wide OR and the oldest-entry search off the pick's
// path. Being a cycle old costs nothing in legality (the timers decide that) and only
// delays a guard by one cycle.
`include "mc_params.svh"

module mc_policy (
    input logic clk,
    input logic rst_n,

    input logic [`MC_QUEUE_DEPTH-1:0]                 wait_vec,
    input logic [`MC_QUEUE_DEPTH-1:0]                 hit_vec,
    input logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank,
    input logic [       `MC_QA_W-1:0]                 head,
    input logic [`MC_QUEUE_DEPTH-1:0]                 after,
    input logic [         `MC_NB-1:0]                 bank_open,

    output logic [    `MC_NB-1:0] hit_waiting,
    output logic                  old_valid,
    output logic [  `MC_QA_W-1:0] old_idx,
    output logic [`MC_BANK_W-1:0] old_bank,
    output logic                  old_conflict
);

  logic [`MC_NB-1:0] hit_waiting_q, hit_waiting_d;
  logic old_valid_q, old_found, old_conflict_q, old_conflict_d;
  logic [`MC_QA_W-1:0] old_idx_q, old_pick;
  logic [`MC_BANK_W-1:0] old_bank_q, old_bank_d;
  logic [`MC_QUEUE_DEPTH-1:0] conflict;  // the entry's bank is open on another row

  mc_pick_oldest u_oldest (
      .req  (wait_vec),
      .head,
      .after,
      .found(old_found),
      .idx  (old_pick)
  );

  always_comb begin
    hit_waiting_d = '0;
    for (int e = 0; e < `MC_QUEUE_DEPTH; e++) begin
      if (wait_vec[e] && hit_vec[e]) hit_waiting_d[e_bank[e]] = 1'b1;
    end
    for (int e = 0; e < `MC_QUEUE_DEPTH; e++) begin
      conflict[e] = bank_open[e_bank[e]] && !hit_vec[e];  // beside the search, not after it
    end
    old_bank_d = e_bank[old_pick];
    old_conflict_d = old_found && conflict[old_pick];
  end

  assign hit_waiting  = hit_waiting_q;
  assign old_valid    = old_valid_q;
  assign old_idx      = old_idx_q;
  assign old_bank     = old_bank_q;
  assign old_conflict = old_conflict_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      hit_waiting_q  <= '0;
      old_valid_q    <= 1'b0;
      old_conflict_q <= 1'b0;
    end else begin
      hit_waiting_q  <= hit_waiting_d;
      old_valid_q    <= old_found;
      old_conflict_q <= old_conflict_d;
    end
  end

  // Read only while old_valid is high, so they need no reset.
  always_ff @(posedge clk) begin
    old_idx_q  <= old_pick;
    old_bank_q <= old_bank_d;
  end

endmodule : mc_policy
