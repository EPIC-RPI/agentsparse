// Module:     asp_fp_ctrl_local
// Function:   The start/done handshake of one task, run beside the task in its SLR: the
//             kernel's held start (arriving through register stages) becomes one start
//             request to the task, and the task's done becomes one registered pulse back
//             (asp floorplan apply, rule 3). One job per start: a new one begins only after
//             the held start has fallen.
// Golden:     model/asp_fp_ctrl_local.py::ctrl_local
// Latency:    1 cycle from fsm_start to task_start; 1 cycle from task_done to done_pulse
// Interfaces: kernel start [level]: fsm_start (the kernel FSM's start, held, registered);
//             task [req/resp]: task_start, task_accept, task_done (the task's ap_start,
//               ap_ready, ap_done);
//             done [pulse]: done_pulse (registered)
// Parameters: none
//
// asp floorplan apply writes keep_hierarchy on every instance: a cell of its own, which
// the floorplan pins in the task's SLR.

module asp_fp_ctrl_local (
    input logic clk,
    input logic rst_n,

    input logic fsm_start,

    output logic task_start,
    input  logic task_accept,
    input  logic task_done,

    output logic done_pulse
);
  // IDLE: wait for start; START: request until the task accepts; RUN: wait for done;
  // DONE: the pulse cycle; WAIT_FALL: wait for the held start to drop
  typedef enum logic [2:0] {
    IDLE,
    START,
    RUN,
    DONE,
    WAIT_FALL
  } state_e;

  state_e state_q, state_d;
  logic finish;  // the task reports done this cycle
  logic done_q;

  always_comb begin
    state_d = state_q;
    finish  = 1'b0;
    unique case (state_q)
      IDLE: if (fsm_start) state_d = START;
      START: begin
        if (task_accept && task_done) begin
          state_d = DONE;
          finish  = 1'b1;
        end else if (task_accept) begin
          state_d = RUN;
        end
      end
      RUN: begin
        if (task_done) begin
          state_d = DONE;
          finish  = 1'b1;
        end
      end
      DONE: state_d = WAIT_FALL;
      WAIT_FALL: if (!fsm_start) state_d = IDLE;
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= IDLE;
    else state_q <= state_d;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) done_q <= 1'b0;
    else done_q <= finish;
  end

  assign task_start = (state_q == START);
  assign done_pulse = done_q;
endmodule
