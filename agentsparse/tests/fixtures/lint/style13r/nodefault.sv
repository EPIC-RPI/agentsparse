// Module:     nodefault
// Function:   Lint fixture (v1.3 S7): a state machine written as one `unique case` without
//             a `default` arm: the form passes, the missing arm is a note (round 2).
// Golden:     model/demo.py::nodefault
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module nodefault (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    output logic busy
);
  typedef enum logic {
    IDLE,
    RUN
  } state_e;
  state_e state_q, state_d;
  always_comb begin
    state_d = state_q;
    unique case (state_q)
      IDLE: if (start) state_d = RUN;
      RUN:  state_d = IDLE;
    endcase
  end
  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= IDLE;
    else state_q <= state_d;
  end
  assign busy = state_q != IDLE;
endmodule
