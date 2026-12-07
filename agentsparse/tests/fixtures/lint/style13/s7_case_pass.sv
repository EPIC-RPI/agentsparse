// Module:     s7_case_pass
// Function:   Lint fixture, hardware-style v1.3 S7: a state machine as an enum, one
//             `unique case (state_q)` with a default arm in the block that sets
//             `state_d`, and the register loaded from `state_d`; outputs decoded from
//             the state, in an assign and beside the case (a decode is no `if`).
// Golden:     model/demo.py::s7_case_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s7_case_pass (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic last,
    output logic busy,
    output logic idle
);
  typedef enum logic [1:0] {
    IDLE,
    LOAD,
    SUM
  } state_e;
  state_e state_q, state_d;

  always_comb begin
    idle    = (state_q == IDLE);
    state_d = state_q;
    unique case (state_q)
      IDLE: if (start) state_d = LOAD;
      LOAD: if (last) state_d = SUM;
      SUM: state_d = IDLE;
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= IDLE;
    else state_q <= state_d;
  end

  assign busy = state_q != IDLE;
endmodule
