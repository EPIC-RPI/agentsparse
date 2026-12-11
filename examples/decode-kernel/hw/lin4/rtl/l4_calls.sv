// Module:     l4_calls
// Function:   The engine's counters of one kernel call, for its END token: the tokens
//             sent since the previous END (the call's commands, END not counted) and the
//             first nonzero status among them. An END token clears both: the task is
//             detached and never reset between calls, so a call ends at its END.
// Golden:     model/l4c.py::calls
// Latency:    1 cycle from a token's handshake to count and first
// Interfaces: token [valid-only]: tok_valid, tok_end, tok_status (a token's handshake:
//               whether it is END's, and its status);
//             call [level]: count, first
// Parameters: ST_W, CALL_W

`include "params.svh"

module l4_calls #(
    parameter int unsigned ST_W   = `ST_W,   // status bits
    parameter int unsigned CALL_W = `CALL_W  // bits of a call's command count
) (
    input logic clk,
    input logic rst_n,

    input logic            tok_valid,
    input logic            tok_end,
    input logic [ST_W-1:0] tok_status,

    output logic [CALL_W-1:0] count,
    output logic [  ST_W-1:0] first
);

  logic [CALL_W-1:0] count_q;
  logic [  ST_W-1:0] first_q;
  logic call_end, cmd_done, first_set;

  assign call_end  = tok_valid && tok_end;
  assign cmd_done  = tok_valid && !tok_end;
  assign first_set = cmd_done && (first_q == '0);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      count_q <= '0;
      first_q <= '0;
    end else if (call_end) begin
      count_q <= '0;
      first_q <= '0;
    end else begin
      if (cmd_done) count_q <= count_q + CALL_W'(1);
      if (first_set) first_q <= tok_status;
    end
  end

  assign count = count_q;
  assign first = first_q;

endmodule : l4_calls
