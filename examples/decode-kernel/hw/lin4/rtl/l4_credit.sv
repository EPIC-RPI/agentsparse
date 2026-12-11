// Module:     l4_credit
// Function:   Rows in flight: a row is admitted at its header and retired at its output
//             handshake; ok while fewer than ROWQ are in flight, so the row FIFOs can
//             never overflow.
// Golden:     model/l4.py::credit
// Latency:    1 cycle from an admit or retire to count and ok (both registers)
// Interfaces: events [pulse]: admit, retire;
//             state [level]: ok, count
// Parameters: ROWQ

`include "params.svh"

module l4_credit #(
    parameter int unsigned ROWQ = `ROWQ,  // rows in flight at most
    localparam int unsigned CW = $clog2(ROWQ + 1)  // count bits
) (
    input logic clk,
    input logic rst_n,

    input  logic          admit,
    input  logic          retire,
    output logic          ok,
    output logic [CW-1:0] count
);

  logic [CW-1:0] count_d, count_q;
  logic ok_d, ok_q;  // ok is a register: it gates the weight stream's ready
  assign count_d = count_q + CW'(admit) - CW'(retire);
  assign ok_d    = count_d < CW'(ROWQ);
  assign ok      = ok_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      count_q <= '0;
      ok_q    <= 1'b1;
    end else begin
      count_q <= count_d;
      ok_q    <= ok_d;
    end
  end

  assign count = count_q;

endmodule : l4_credit
