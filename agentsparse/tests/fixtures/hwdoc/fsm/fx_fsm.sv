// Module:     fx_fsm
// Function:   A three-state sequencer: IDLE until go, RUN until last, DONE for one cycle.
// Golden:     none (structural)
// Latency:    1 cycle per state
// Interfaces: go, last (in); busy, done (out)
// Parameters: none

module fx_fsm (
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    input  logic last,
    output logic busy,
    output logic done
);

  typedef enum logic [1:0] {
    S_IDLE,  // waiting for go
    S_RUN,   // running until last
    S_DONE   // one cycle, then idle
  } state_t;

  state_t state_d, state_q;
  logic flag_d, flag_q;  // a one-bit enum would be refused by yosys; this is a plain bit

  fx_tog u_tog (
      .clk  (clk),
      .rst_n(rst_n),
      .flip (done),
      .phase()
  );

  always_comb begin
    state_d = state_q;
    case (state_q)
      S_IDLE:  if (go) state_d = S_RUN;
      S_RUN:   if (last) state_d = S_DONE;
      S_DONE:  state_d = S_IDLE;
      default: state_d = S_IDLE;
    endcase
    flag_d = flag_q ^ go;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      flag_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      flag_q  <= flag_d;
    end
  end

  assign busy = state_q != S_IDLE;
  assign done = state_q == S_DONE;

endmodule
