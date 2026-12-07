// Module:     enum_fsm
// Function:   Stress fixture: a typed enum state machine with a named block.
// Golden:     model/stress.py::enum_fsm
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module enum_fsm #(
    parameter int W = 8  // payload width
) (
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    output logic busy
);
  typedef enum logic [1:0] {
    IDLE,
    RUN,
    DONE
  } state_e;
  state_e state_q, state_d;

  always_comb begin : p_next
    state_d = state_q;
    unique case (state_q)
      IDLE: if (go) state_d = RUN;
      RUN: state_d = DONE;
      default: state_d = IDLE;
    endcase
  end : p_next

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= IDLE;
    else state_q <= state_d;
  end
  assign busy = state_q != IDLE;
endmodule
