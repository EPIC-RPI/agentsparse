// Module:     h7_bitfalsepos
// Function:   Registered stream stage.
// Golden:     model/snip.py::h7_bitfalsepos
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data; out [stream]: out_valid, out_ready, out_data
// Parameters: W

module h7_bitfalsepos #(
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

  logic [1:0] pair;  // ready copy and valid copy
  assign pair[0] = out_ready;
  assign pair[1] = valid_q;
  assign out_valid = pair[1];
  assign out_data  = data_q;

endmodule
