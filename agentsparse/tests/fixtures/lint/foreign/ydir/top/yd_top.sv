// Module:     yd_top
// Function:   A stage whose output valid is gated by its ready (the S6 defect), around a
//             register from the library directory.
// Golden:     model/fixture.py::yd_top
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready; out [stream]: out_valid, out_ready
// Parameters: none

module yd_top (
    input  logic clk,
    input  logic rst_n,
    input  logic in_valid,
    output logic in_ready,
    output logic out_valid,
    input  logic out_ready
);

  logic held;  // the registered input valid

  yd_hold u_hold (
      .clk  (clk),
      .rst_n(rst_n),
      .d    (in_valid),
      .q    (held)
  );

  assign out_valid = held & out_ready;
  assign in_ready  = out_ready;

endmodule
