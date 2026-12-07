// Module:     mc_pick_oldest
// Function:   Of the queue entries whose request bit is set, picks the oldest: the first
//             one at or after the queue head, going round the circular buffer.
// Golden:     model/sched.py::pick_oldest
// Latency:    combinational
// Interfaces: req (one bit per queue entry), head (index of the oldest entry), after
//             (entries at or after head: kept as a register by mc_queue) -> found, idx
//             (no handshake)
// Parameters: QUEUE_DEPTH, QA_W
//
// Entries are allocated in arrival order round a circular buffer, so the oldest request
// is the first one at an index >= head (the after mask), or, if there is none, the first
// one at all.
// Two first-set trees answer both questions at once (no rotation of the vector); this is
// the "first come" half of FCFS and FR-FCFS (Rixner et al., ISCA 2000).
`include "mc_params.svh"

module mc_pick_oldest (
    input  logic [`MC_QUEUE_DEPTH-1:0] req,
    input  logic [       `MC_QA_W-1:0] head,
    input  logic [`MC_QUEUE_DEPTH-1:0] after,
    output logic                       found,
    output logic [       `MC_QA_W-1:0] idx
);

  localparam int unsigned D = `MC_QUEUE_DEPTH;  // entries

  logic late_found, any_found;
  logic [`MC_QA_W-1:0] late_idx, any_idx;

  mc_first_set #(
      .N(D)
  ) u_late (
      .req  (req & after),
      .found(late_found),
      .idx  (late_idx)
  );
  mc_first_set #(
      .N(D)
  ) u_any (
      .req  (req),
      .found(any_found),
      .idx  (any_idx)
  );

  assign found = any_found;
  assign idx   = late_found ? late_idx : (any_found ? any_idx : head);

endmodule : mc_pick_oldest
