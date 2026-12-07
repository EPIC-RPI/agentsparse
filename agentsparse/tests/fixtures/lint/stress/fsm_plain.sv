// Module:     fsm_plain
// Function:   Stress fixture: a state machine on a plain logic vector (S7).
// Golden:     model/stress.py::fsm_plain
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module fsm_plain #(
    parameter int W = 8  // payload width
) (
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    output logic busy
);
  localparam logic [1:0] IDLE = 2'd0;  // waiting
  localparam logic [1:0] RUN = 2'd1;  // working
  logic [1:0] state_q, state_d;

  always_comb begin
    state_d = state_q;
    case (state_q)
      IDLE: if (go) state_d = RUN;
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= '0;
    else state_q <= state_d;
  end
  assign busy = state_q != IDLE;
endmodule
