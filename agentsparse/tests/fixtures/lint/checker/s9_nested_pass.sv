// Module:     s9_nested_pass
// Function:   Lint fixture: the same shapes as s9_nested_flag (a nested enable, a
//             case, a lane slice) at constant indices: no storage, no S9 finding (S3
//             still rejects the case).
// Golden:     model/demo.py::s9_nested_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_nested_pass #(
    parameter int unsigned W = 16,  // word width
    parameter int unsigned N = 4    // words
) (
    input  logic         clk,
    input  logic         we,
    input  logic         sel,
    input  logic         hi,
    input  logic [W-1:0] wdata,
    output logic [W-1:0] rdata
);
  localparam int unsigned HW = W / 2;  // half a word
  localparam int unsigned LAST = N - 1;  // the last word
  logic [W-1:0] a_q[N];  // words written under a nested enable
  logic [W-1:0] b_q[N];  // words written in a case
  logic [W-1:0] c_q[N];  // words written by halves

  always_ff @(posedge clk) begin
    if (we) begin
      if (sel) a_q[LAST] <= wdata;
    end
    case (sel)  // S3
      1'b1: b_q[0] <= wdata;
      default: ;
    endcase
    if (hi) c_q[LAST][HW-1:0] <= wdata[HW-1:0];
  end

  assign rdata = a_q[LAST] ^ b_q[0] ^ c_q[LAST];
endmodule
