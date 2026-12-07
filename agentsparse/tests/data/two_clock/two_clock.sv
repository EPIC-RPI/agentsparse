// Two clock domains: clk, which the flow constrains (one create_clock on the clock port),
// and clk2, which nothing constrains. The clock-coverage check (hwtools/tcl/asp_clocks.tcl,
// hwtools.vivado.clock_coverage) must refuse its timing: the qb registers are untimed.
// Vendor check only (tests/test_clock_coverage.py names the command).
module two_clock (
    input  logic       clk,
    input  logic       clk2,
    input  logic [7:0] a,
    input  logic [7:0] b,
    output logic [7:0] qa,
    output logic [7:0] qb
);
  always_ff @(posedge clk) qa <= qa + a;
  always_ff @(posedge clk2) qb <= qb ^ (b + qb);
endmodule
