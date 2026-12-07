// Module:     s7_forms
// Function:   Lint fixture (v1.3 S7): `if` over the state in the next-state block in two more
//             forms, `inside` and a bit of the state.
// Golden:     model/demo.py::s7_forms
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s7_forms (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    output logic busy
);
  typedef enum logic [1:0] {
    IDLE = 2'b00,
    RUN  = 2'b01,
    DONE = 2'b10
  } state_e;
  state_e a_state_q, a_state_d, b_state_q, b_state_d;
  always_comb begin
    a_state_d = a_state_q;
    if (a_state_q inside {RUN, DONE}) a_state_d = IDLE;  // S7
    else
      unique case (a_state_q)
        IDLE: if (start) a_state_d = RUN;
        default: a_state_d = IDLE;
      endcase
  end
  always_comb begin
    b_state_d = b_state_q;
    if (b_state_q[0]) b_state_d = DONE;  // S7
    else
      unique case (b_state_q)
        IDLE: if (start) b_state_d = RUN;
        default: b_state_d = IDLE;
      endcase
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      a_state_q <= IDLE;
      b_state_q <= IDLE;
    end else begin
      a_state_q <= a_state_d;
      b_state_q <= b_state_d;
    end
  end
  assign busy = (a_state_q != IDLE) || (b_state_q != IDLE);
endmodule
