// Module: gather_count
// Function: Counts the beats delivered to the consumer.
// Golden: model/gather.py::count_beats
// Latency: 1 cycle
// Interfaces: rsp (rsp_valid / rsp_ready), ready/valid
// Parameters: none
module gather_count (
  input logic clk
);
endmodule
