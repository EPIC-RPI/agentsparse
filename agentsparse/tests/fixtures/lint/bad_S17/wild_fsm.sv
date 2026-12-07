// Module:     wild_fsm
// Function:   Lint fixture: a state machine whose module imports its package (S17).
// Golden:     model/demo.py::wild_fsm
// Latency:    1 cycle
// Interfaces: go [pulse]: go;
//             busy [level]: busy
// Parameters: none

module wild_fsm
  import fsm_pkg::*;
(
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    output logic busy
);
  st_t state_q, state_d;

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      IDLE: if (go) state_d = RUN;
      RUN: state_d = DONE;
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= IDLE;
    else state_q <= state_d;
  end

  assign busy = (state_q != IDLE);
endmodule
