// Two counters of one tick: a resets asynchronously from rst_ni (a vendored cell's style),
// b synchronously from rst_n. With rst_ni equal to rst_n, as every shell drives it and
// harness/reset.py::follow does in a bench, they agree in every cycle.
module rstni_pair (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       rst_ni,
    input  logic       tick,
    output logic [3:0] a,
    output logic [3:0] b
);

  logic [3:0] a_q, b_q;

  always_ff @(posedge clk or negedge rst_ni) begin
    if (!rst_ni) a_q <= '0;
    else if (tick) a_q <= a_q + 4'd1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) b_q <= '0;
    else if (tick) b_q <= b_q + 4'd1;
  end

  assign a = a_q;
  assign b = b_q;

endmodule
