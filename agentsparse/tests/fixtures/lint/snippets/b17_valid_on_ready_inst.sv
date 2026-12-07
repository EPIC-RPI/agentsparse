// Module:     b17_valid_on_ready_inst
// Function:   Registered stream stage.
// Golden:     model/snip.py::b17_valid_on_ready_inst
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data; out [stream]: out_valid, out_ready, out_data
// Parameters: W

module b17_valid_on_ready_inst #(
    parameter int W = 8  // width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data
);

  logic valid_d, valid_q;  // output register holds an element
  logic [W-1:0] data_d, data_q;  // output element

  always_comb begin
    in_ready = !valid_q || out_ready;
    valid_d  = valid_q;
    data_d   = data_q;
    if (in_valid && in_ready) begin
      valid_d = 1'b1;
      data_d  = in_data;
    end else if (out_ready) begin
      valid_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_q <= 1'b0;
      data_q  <= '0;
    end else begin
      valid_q <= valid_d;
      data_q  <= data_d;
    end
  end

  b17_gate u_gate (
      .a(valid_q),
      .b(out_ready),
      .y(out_valid)
  );
  assign out_data = data_q;

endmodule
