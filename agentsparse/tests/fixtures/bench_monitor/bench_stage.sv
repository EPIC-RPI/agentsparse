// Module:     bench_stage
// Function:   Test fixture for the protocol monitor under flow.tb.Bench timing: one
//             registered stream stage (as the template's keep_filter) with a selectable
//             planted handshake bug.
// Golden:     none (structural)
// Latency:    1 cycle from an accepted input to the output register
// Interfaces: bug [static]: bug (0 none; 1 payload gated by out_ready, a quiet bus;
//               2 out_valid dropped while stalled);
//             in [stream]: in_valid, in_ready, in_data;
//             out [stream]: out_valid, out_ready, out_data, out_keep
// Parameters: none (module parameter W, the payload width)

module bench_stage #(
    parameter int unsigned W = 16  // payload bits
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [  1:0] bug,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data,
    output logic         out_keep
);

  localparam logic [1:0] GATE = 1, DROP = 2;  // the planted bugs

  logic v_q, v_d;
  logic [W-1:0] d_q, d_d;
  logic push_valid, push_ready;  // an internal valid/ready pair with no payload of its own

  assign in_ready = !v_q || out_ready;
  assign push_valid = in_valid;
  assign push_ready = in_ready;

  always_comb begin
    v_d = v_q && !out_ready;
    d_d = d_q;
    if (push_valid && push_ready) begin
      v_d = 1'b1;
      d_d = in_data;
    end else if (v_q && !out_ready && bug == DROP) begin
      v_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v_q <= 1'b0;
      d_q <= '0;
    end else begin
      v_q <= v_d;
      d_q <= d_d;
    end
  end

  assign out_valid = v_q;
  assign out_data  = (bug == GATE && !out_ready) ? '0 : d_q;
  assign out_keep  = (bug == GATE) ? out_ready && d_q[0] : d_q[0];

endmodule : bench_stage
