// Module:     fp_scoped
// Function:   Registers one word whose type is named by package scope.
// Golden:     model/fixture.py::fp_scoped
// Latency:    1 cycle
// Interfaces: in [level]: d; out [level]: q
// Parameters: none

module fp_scoped (
    input  logic                clk,
    input  fp_width_pkg::word_t d,
    output fp_width_pkg::word_t q
);

  fp_width_pkg::word_t q_q;  // the registered word

  always_ff @(posedge clk) begin
    q_q <= d;
  end

  assign q = q_q;

endmodule
