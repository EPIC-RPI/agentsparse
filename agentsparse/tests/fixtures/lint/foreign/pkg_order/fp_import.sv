// Module:     fp_import
// Function:   Registers one word whose type comes from an imported package.
// Golden:     model/fixture.py::fp_import
// Latency:    1 cycle
// Interfaces: in [level]: d; out [level]: q
// Parameters: none

module fp_import
  import fp_width_pkg::*;
(
    input  logic  clk,
    input  word_t d,
    output word_t q
);

  word_t q_q;  // the registered word

  always_ff @(posedge clk) begin
    q_q <= d;
  end

  assign q = q_q;

endmodule
