// Module:     fx_lane
// Function:   One lane: accumulates in_data into acc_q while in_valid is high.
// Golden:     model/fx.py::lane
// Latency:    1 cycle
// Interfaces: in (in_valid, in_data), no handshake; acc out
// Parameters: none (module parameter WIDTH, set by the instance)

module fx_lane #(
    parameter int WIDTH = 8  // data bits
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             in_valid,
    input  logic [WIDTH-1:0] in_data,
    output logic [WIDTH-1:0] acc
);

  logic [WIDTH-1:0] acc_d, acc_q;  // running sum

  always_comb begin
    acc_d = acc_q;
    if (in_valid) acc_d = acc_q + in_data;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) acc_q <= '0;
    else acc_q <= acc_d;
  end

  assign acc = acc_q;

endmodule
