// Module: gather_addr
// Function: Turns one block index into one read request of BLOCK beats.
// Golden: model/gather.py::block_address
// Latency: 1 cycle
// Interfaces: idx (idx_valid / idx_ready / idx_data), ready/valid; req (req_valid / req_ready / req_addr), ready/valid
// Parameters: BLOCK
module gather_addr (
  input logic clk
);
endmodule
