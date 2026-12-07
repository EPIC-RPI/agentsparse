// Module:     fsm
// Function:   Lint fixture: a state machine on a plain logic vector.
// Golden:     model/demo.py::fsm
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module fsm (
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    output logic busy
);
  localparam logic [1:0] S_IDLE = 2'd0;  // waiting for go
  localparam logic [1:0] S_RUN = 2'd1;  // one busy cycle
  localparam logic [1:0] S_DONE = 2'd2;  // back to idle next

  logic [1:0] state_q, state_d;

  always_comb begin
    state_d = state_q;
    case (state_q)
      S_IDLE:  if (go) state_d = S_RUN;
      S_RUN:   state_d = S_DONE;
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= S_IDLE;
    else state_q <= state_d;
  end

  assign busy = state_q == S_RUN;
endmodule
