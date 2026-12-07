// Module:     s7_case_flag
// Function:   Lint fixture, hardware-style v1.3 S7: state machines that are not one
//             `case` on the state register: an if-chain over the state, a state register
//             loaded with a constant in the clocked block, a reverse case over one-hot
//             state bits. A plain `case` without `unique` and `default` is a note, not a
//             finding, in round 1 (b_state).
// Golden:     model/demo.py::s7_case_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s7_case_flag (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic last,
    output logic busy,
    output logic hot
);
  typedef enum logic [1:0] {
    IDLE,
    LOAD,
    SUM
  } state_e;
  state_e a_state_q, a_state_d, b_state_q, b_state_d, c_state_q;
  localparam int unsigned H_IDLE = 0;  // one-hot bit of the idle state
  localparam int unsigned H_RUN = 1;  // one-hot bit of the run state
  logic [1:0] h_state_q, h_state_d;

  always_comb begin
    h_state_d = h_state_q;
    unique case (1'b1)  // S7
      h_state_q[H_IDLE]: if (start) h_state_d = 2'b10;
      h_state_q[H_RUN]:  if (last) h_state_d = 2'b01;
      default: h_state_d = 2'b01;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) h_state_q <= 2'b01;
    else h_state_q <= h_state_d;
  end

  assign hot = h_state_q[H_RUN];

  always_comb begin  // S7
    a_state_d = a_state_q;
    if (a_state_q == IDLE && start) a_state_d = LOAD;  // S7
    else if (last) a_state_d = SUM;
  end

  always_comb begin
    b_state_d = b_state_q;
    case (b_state_q)
      IDLE: if (start) b_state_d = LOAD;
      LOAD: if (last) b_state_d = SUM;
      SUM: b_state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      a_state_q <= IDLE;
      b_state_q <= IDLE;
      c_state_q <= IDLE;
    end else begin
      a_state_q <= a_state_d;
      b_state_q <= b_state_d;
      if (start) c_state_q <= LOAD;  // S7
    end
  end

  assign busy = (a_state_q != IDLE) || (b_state_q != IDLE) || (c_state_q != IDLE);
endmodule
